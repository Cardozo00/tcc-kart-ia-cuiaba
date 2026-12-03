"""
Leitor dos arquivos .xrk da AiM (MyChron 5/6, Solo 2 DL...) e conversao do GPS
para o sistema local da pista.

O .xrk e binario e nao tem documentacao publica. A estrutura abaixo foi
levantada lendo os arquivos do piloto byte a byte:

- Blocos de cabecalho:  "<h" + etiqueta (4 bytes) + tamanho (uint32) + versao
  (1 byte) + ">" + conteudo, fechados por "<" + etiqueta + soma (2 bytes) + ">".
  Etiquetas usadas: CNF (configuracao, com um CHS por canal), CHS (canal: nome
  curto, nome longo, periodo de amostragem e tamanho do dado), GPS (um fix do
  receptor), LAP (fim de cada volta), RCR (piloto), VEH (kart), CMP
  (campeonato), VTY (tipo de sessao), TMD/TMT (data e hora).
- Amostras:  "(S" + instante (uint32, ms) + canal (uint16) + dado + ")".
             "(M" + instante + canal + quantidade (uint16) + dados + ")".
- GPS: 56 bytes = instante (uint32, ms) + mensagem NAV-SOL do u-blox (posicao e
  velocidade em ECEF, em cm e cm/s, precisao, satelites).
- LAP: numero da volta (uint16, offset 2), duracao (uint32 ms, offset 4) e
  instante do fim (uint32 ms, offset 16).

Coordenadas: ECEF -> latitude/longitude (elipsoide GRS80, SIRGAS 2000) ->
UTM fuso 21 Sul -> local da pista (x = E - 597560,396; y = N - 8290903,961),
o mesmo sistema do projeto executivo do kartodromo.

Uso pela linha de comando:
    python telemetria_xrk.py data/telemetria/xrk/*.xrk
"""

import glob
import math
import os
import struct
import sys
from collections import defaultdict

import numpy as np


UTM_E0 = 597560.396
UTM_N0 = 8290903.961
UTM_ZONE = 21

_A = 6378137.0
_F = 1 / 298.257222101          # GRS80
_E2 = _F * (2 - _F)

ROOT = os.path.dirname(os.path.abspath(__file__))
XRK_DIR = os.path.join(ROOT, "data", "telemetria", "xrk")
# translacao de cada sessao que casa o GPS com o asfalto do projeto (gerado por
# ferramentas/construir_tracado_piloto.py). O GPS do MyChron, sem correcao
# diferencial, tem erro absoluto de 1 a 4 m que muda de sessao para sessao.
REGISTRO_JSON = os.path.join(ROOT, "data", "telemetria", "registro_gps.json")


# ----------------------------------------------------------- coordenadas ---
def ecef_to_lla(x, y, z):
    """ECEF (m) -> latitude, longitude (graus) e altura elipsoidal (m)."""
    x, y, z = (np.asarray(a, dtype=np.float64) for a in (x, y, z))
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - _E2))
    h = np.zeros_like(p)
    for _ in range(6):
        n = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - _E2 * n / (n + h)))
    return np.degrees(lat), np.degrees(lon), h


def lla_to_utm(lat, lon, zone=UTM_ZONE):
    """Latitude/longitude (graus) -> UTM (E, N) no hemisferio sul."""
    k0 = 0.9996
    lat = np.radians(np.asarray(lat, dtype=np.float64))
    lon = np.radians(np.asarray(lon, dtype=np.float64))
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    ep2 = _E2 / (1 - _E2)
    n = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    t = np.tan(lat) ** 2
    c = ep2 * np.cos(lat) ** 2
    a = np.cos(lat) * (lon - lon0)
    e4, e6 = _E2 ** 2, _E2 ** 3
    m = _A * ((1 - _E2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * lat
              - (3 * _E2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * np.sin(2 * lat)
              + (15 * e4 / 256 + 45 * e6 / 1024) * np.sin(4 * lat)
              - (35 * e6 / 3072) * np.sin(6 * lat))
    east = 500000 + k0 * n * (a + (1 - t + c) * a ** 3 / 6
                              + (5 - 18 * t + t * t + 72 * c - 58 * ep2) * a ** 5 / 120)
    north = k0 * (m + n * np.tan(lat) * (a ** 2 / 2 + (5 - t + 9 * c + 4 * c * c) * a ** 4 / 24
                                         + (61 - 58 * t + t * t + 600 * c - 330 * ep2) * a ** 6 / 720))
    return east, north + 10000000.0


def lla_to_local(lat, lon):
    e, n = lla_to_utm(lat, lon)
    return e - UTM_E0, n - UTM_N0


def ecef_vel_to_enu(lat, lon, vx, vy, vz):
    la, lo = np.radians(lat), np.radians(lon)
    ve = -np.sin(lo) * vx + np.cos(lo) * vy
    vn = -np.sin(la) * np.cos(lo) * vx - np.sin(la) * np.sin(lo) * vy + np.cos(la) * vz
    vu = np.cos(la) * np.cos(lo) * vx + np.cos(la) * np.sin(lo) * vy + np.sin(la) * vz
    return ve, vn, vu


# ------------------------------------------------------------ leitor XRK ---
def read_xrk(path):
    """Le o arquivo e devolve os blocos crus: canais, metadados, voltas,
    mensagens GPS e amostras por canal."""
    with open(path, "rb") as f:
        d = f.read()
    n = len(d)
    chans, meta, laps, gps = {}, {}, [], []
    samples = defaultdict(list)
    i = 0
    while i < n:
        b = d[i:i + 2]
        if b == b"<h":
            tag = d[i + 2:i + 6].rstrip(b"\0").decode("latin1").strip()
            ln = struct.unpack_from("<I", d, i + 6)[0]
            p = d[i + 12:i + 12 + ln]
            if tag == "CNF":          # bloco de configuracao: desce nos CHS internos
                i += 12
                continue
            if tag == "CHS":
                idx = struct.unpack_from("<H", p, 0)[0]
                chans[idx] = {
                    "curto": p[24:32].split(b"\0")[0].decode("latin1"),
                    "nome": p[32:56].split(b"\0")[0].decode("latin1"),
                    "periodo_us": struct.unpack_from("<I", p, 64)[0],
                    "tamanho": struct.unpack_from("<I", p, 72)[0],
                }
            elif tag == "GPS":
                gps.append(p)
            elif tag == "LAP":
                numero, dur = struct.unpack_from("<HI", p, 2)
                fim = struct.unpack_from("<I", p, 16)[0]
                laps.append((numero, dur, fim))
            elif tag in ("RCR", "VEH", "CMP", "VTY", "NDV", "TMD", "TMT"):
                txt = p.split(b"\0")[0].decode("latin1").strip()
                if txt:
                    meta[tag] = txt
            i += 12 + ln
            continue
        if d[i:i + 1] == b"<" and d[i + 7:i + 8] == b">":   # fechamento de bloco
            i += 8
            continue
        if b == b"(S":
            tc, ch = struct.unpack_from("<IH", d, i + 2)
            sz = chans[ch]["tamanho"]
            samples[ch].append((tc, d[i + 8:i + 8 + sz]))
            i += 9 + sz
            continue
        if b == b"(M":
            tc, ch, cnt = struct.unpack_from("<IHH", d, i + 2)
            sz = chans[ch]["tamanho"]
            per = chans[ch]["periodo_us"] // 1000
            for k in range(cnt):
                samples[ch].append((tc + k * per, d[i + 10 + k * sz:i + 10 + (k + 1) * sz]))
            i += 11 + cnt * sz
            continue
        i += 1   # byte fora de qualquer registro (nao ocorre nos arquivos testados)
    return {"canais": chans, "meta": meta, "voltas": laps, "gps": gps, "amostras": samples}


def _channel_int16(raw, short_name):
    for idx, c in raw["canais"].items():
        if c["curto"] == short_name and c["tamanho"] == 2 and raw["amostras"].get(idx):
            s = raw["amostras"][idx]
            t = np.array([a for a, _ in s], dtype=np.float64) / 1000.0
            v = np.array([struct.unpack("<h", b)[0] for _, b in s], dtype=np.float64)
            return t, v
    return None


# --------------------------------------------------------------- sessao ---
class Volta:
    def __init__(self, sessao, numero, tempo_s, t_ini, t_fim):
        self.sessao = sessao
        self.numero = numero
        self.tempo_s = tempo_s
        self.t_ini = t_ini
        self.t_fim = t_fim
        self.distancia_m = 0.0
        self.valida = False
        self.motivo = ""

    @property
    def ponto_fim(self):
        g = self.sessao
        return (float(np.interp(self.t_fim, g.t, g.x)), float(np.interp(self.t_fim, g.t, g.y)))

    def amostras(self):
        """GPS da volta: dict com t (s desde o inicio da volta), x, y, v (m/s),
        rumo (rad, a partir do Leste, anti-horario) e rpm."""
        g = self.sessao
        m = (g.t >= self.t_ini) & (g.t <= self.t_fim)
        out = {
            "t": g.t[m] - self.t_ini, "x": g.x[m], "y": g.y[m], "v": g.v[m], "rumo": g.rumo[m],
            "alt": g.alt[m],
        }
        if g.rpm is not None:
            out["rpm"] = np.interp(g.t[m], g.rpm[0], g.rpm[1])
        return out

    @property
    def nome(self):
        return f"{self.sessao.nome} v{self.numero}"

    def __repr__(self):
        return f"<Volta {self.nome} {self.tempo_s:.3f} s {'ok' if self.valida else self.motivo}>"


class SessaoXRK:
    """Uma sessao (um arquivo .xrk) com o GPS ja no sistema local da pista."""

    def __init__(self, path, aplicar_registro=True):
        self.path = path
        raw = read_xrk(path)
        meta = raw["meta"]
        self.piloto = meta.get("RCR", "")
        self.kart = meta.get("VEH", "")
        self.campeonato = meta.get("CMP", "")
        self.tipo = meta.get("VTY", "")
        self.data = meta.get("TMD", "")
        self.hora = meta.get("TMT", "")
        self.logger = meta.get("NDV", "")
        base = os.path.splitext(os.path.basename(path))[0]
        self.nome = base.rsplit("_", 1)[-1]           # ex.: "0517"
        self.canais = {c["curto"]: c["nome"] for c in raw["canais"].values()}

        rows = []
        for p in raw["gps"]:
            (tc, _itow, _ftow, _wk, fix, _fl, x, y, z, pacc,
             vx, vy, vz, _sacc, _pdop, _r1, nsv) = struct.unpack_from("<IIihBBiiiIiiiIHBB", p, 0)
            rows.append((tc, x, y, z, pacc, vx, vy, vz, nsv, fix))
        g = np.array(rows, dtype=np.float64)
        # descarta fixes sem solucao 2D/3D, com poucos satelites ou imprecisos
        ok = (g[:, 9] >= 2) & (g[:, 9] <= 4) & (g[:, 8] >= 4) & (g[:, 4] < 500)
        self.gps_descartados = int((~ok).sum())
        g = g[ok]
        g = g[np.argsort(g[:, 0], kind="stable")]
        g = g[np.concatenate([[True], np.diff(g[:, 0]) > 0])]
        lat, lon, h = ecef_to_lla(g[:, 1] / 100, g[:, 2] / 100, g[:, 3] / 100)
        self.t = g[:, 0] / 1000.0
        self.lat, self.lon, self.alt = lat, lon, h
        self.x, self.y = lla_to_local(lat, lon)
        ve, vn, _ = ecef_vel_to_enu(lat, lon, g[:, 5] / 100, g[:, 6] / 100, g[:, 7] / 100)
        self.v = np.hypot(ve, vn)                     # velocidade Doppler, m/s
        self.rumo = np.arctan2(vn, ve)
        self.precisao_m = g[:, 4] / 100
        self.satelites = g[:, 8]
        self.taxa_hz = 1.0 / float(np.median(np.diff(self.t)))

        self.rpm = _channel_int16(raw, "RPM")

        self.deslocamento = (0.0, 0.0)
        if aplicar_registro and os.path.exists(REGISTRO_JSON):
            import json
            with open(REGISTRO_JSON, encoding="utf-8") as f:
                reg = json.load(f).get("sessoes", {})
            if os.path.basename(path) in reg:
                r = reg[os.path.basename(path)]
                self.deslocar(r["dx_m"], r["dy_m"])

        self.voltas = []
        for numero, dur, fim in raw["voltas"]:
            v = Volta(self, numero, dur / 1000.0, (fim - dur) / 1000.0, fim / 1000.0)
            m = (self.t >= v.t_ini) & (self.t <= v.t_fim)
            if m.sum() > 2:
                v.distancia_m = float(np.sum(np.hypot(np.diff(self.x[m]), np.diff(self.y[m]))))
            self.voltas.append(v)

    def deslocar(self, dx, dy):
        """Translada o GPS da sessao (registro ao asfalto do projeto)."""
        self.x = self.x + dx
        self.y = self.y + dy
        self.deslocamento = (self.deslocamento[0] + dx, self.deslocamento[1] + dy)

    def __repr__(self):
        return f"<Sessao {self.nome} {self.data} {self.hora} {self.piloto}/{self.kart} {len(self.voltas)} voltas>"


def carregar_sessoes(paths=None, aplicar_registro=True):
    if paths is None:
        paths = sorted(glob.glob(os.path.join(XRK_DIR, "*.xrk")))
    return [SessaoXRK(p, aplicar_registro=aplicar_registro) for p in paths]


def classificar_voltas(sessoes, track=None, tol_dist=0.04, max_fora_m=2.5):
    """Marca cada volta como valida ou nao. Uma volta valida:
    - e completa (distancia dentro de +-4% da mediana das voltas do dia);
    - nao e volta de saida/entrada de box (tempo ate 15% acima da mediana);
    - se `track` for dado, nunca se afasta mais que meia largura + 2,5 m da
      linha central (pega atalhos pelo miolo da pista).
    Devolve a lista de voltas validas, da mais rapida para a mais lenta."""
    todas = [v for s in sessoes for v in s.voltas]
    dists = np.array([v.distancia_m for v in todas])
    tempos = np.array([v.tempo_s for v in todas])
    # mediana das voltas "plausiveis" (descarta parciais muito curtas/longas)
    base = (dists > 0.5 * np.median(dists)) & (dists < 1.5 * np.median(dists))
    d_ref = float(np.median(dists[base]))
    t_ref = float(np.median(tempos[base & (np.abs(dists - d_ref) < tol_dist * d_ref)]))
    for v in todas:
        v.valida, v.motivo = True, ""
        if abs(v.distancia_m - d_ref) > tol_dist * d_ref:
            v.valida = False
            v.motivo = ("incompleta (saída de box, parcial ou atalho)" if v.distancia_m < d_ref
                        else "passou pelo box")
        elif v.tempo_s > 1.15 * t_ref:
            v.valida, v.motivo = False, "volta de box / lenta"
        elif track is not None:
            a = v.amostras()
            hint = None
            pior = 0.0
            for x, y in zip(a["x"][::5], a["y"][::5]):
                hint, s, n = track.project(float(x), float(y), hint, back=40, fwd=60) if hint is not None \
                    else track.project(float(x), float(y))
                pior = max(pior, abs(n) - float(track.half_width_at(s)))
            if pior > max_fora_m:
                v.valida, v.motivo = False, f"saiu do traçado ({pior:.1f} m além da borda)"
    validas = sorted([v for v in todas if v.valida], key=lambda v: v.tempo_s)
    return validas


def resumo(sessoes, validas=None):
    linhas = []
    for s in sessoes:
        linhas.append(f"Sessão {s.nome}: {s.data} {s.hora} | piloto {s.piloto} | kart {s.kart} | "
                      f"{s.campeonato} | {s.tipo} | GPS {s.taxa_hz:.0f} Hz, {len(s.t)} fixes "
                      f"({s.gps_descartados} descartados) | registro ({s.deslocamento[0]:+.2f}, "
                      f"{s.deslocamento[1]:+.2f}) m")
        for v in s.voltas:
            marca = "ok " if v.valida else "-- "
            linhas.append(f"   {marca}volta {v.numero:2d}  {v.tempo_s:7.3f} s  {v.distancia_m:6.0f} m"
                          f"  {'' if v.valida else v.motivo}")
    if validas:
        b = validas[0]
        linhas.append(f"Voltas válidas: {len(validas)} | melhor: {b.tempo_s:.3f} s (sessão {b.sessao.nome}, "
                      f"volta {b.numero}) | média: {np.mean([v.tempo_s for v in validas]):.3f} s")
    return "\n".join(linhas)


if __name__ == "__main__":
    paths = sys.argv[1:] or None
    ss = carregar_sessoes(paths)
    try:
        from tracks import get_track
        tr = get_track("cuiaba_piloto")
    except Exception:
        tr = None
    val = classificar_voltas(ss, tr)
    print(resumo(ss, val))
