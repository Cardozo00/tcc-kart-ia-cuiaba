"""
Reconstroi o tracado que o piloto usa no Kartodromo de Cuiaba a partir de duas
fontes independentes:

1. O GPS das voltas do piloto (MyChron, 25 Hz) diz QUAIS ramais da malha
   asfaltada formam o tracado e o SENTIDO de corrida.
2. O asfalto do Projeto Executivo (data/kartodromo/asfalto.png, extraido do
   PDF vetorial por extrair_asfalto_pdf.py) diz ONDE ficam as bordas reais.

Metodo (linha central por lancamento de raios):
    a) parte da trajetoria GPS da melhor volta, suavizada e reamostrada a 1 m;
    b) em cada ponto, lanca um raio para a esquerda e outro para a direita,
       perpendiculares a linha, ate sair do asfalto -> distancias dl e dr;
    c) desloca o ponto para o meio, (dl - dr)/2, e registra a largura dl + dr;
    d) nas bifurcacoes (onde o asfalto de outro ramal se abre e a largura
       medida explode), o deslocamento e a largura sao interpolados dos trechos
       vizinhos validos;
    e) suaviza, reamostra e repete ate convergir.

A linha de largada/chegada (s = 0) e a linha de cronometragem que o MyChron
usou nas sessoes (mediana dos pontos de fechamento de volta na reta).

Saidas em data/pista/:
    tracado_piloto_linha_central.csv   mesmo formato do tracado2_linha_central.csv
    tracado_piloto_curvas.csv          curvas detectadas pela curvatura
    tracado_piloto_validacao.png       figura de conferencia
    tracado_piloto_validacao.json      numeros da conferencia

Uso:
    python ferramentas/construir_tracado_piloto.py
"""

import csv
import json
import math
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from telemetria_xrk import (  # noqa: E402
    carregar_sessoes, classificar_voltas, UTM_E0, UTM_N0, REGISTRO_JSON,
)

KART_DIR = os.path.join(ROOT, "data", "kartodromo")
PISTA_DIR = os.path.join(ROOT, "data", "pista")
T2_CSV = os.path.join(PISTA_DIR, "tracado2_linha_central.csv")

DS = 1.0                 # espacamento da linha central (m)
RAY_MAX = 16.0           # alcance maximo do raio (m)
RAY_STEP = 0.05
LARGURA_MIN, LARGURA_MAX = 6.5, 13.0   # projeto: 8 m (12 m na reta principal)
KAPPA_CURVA = 1.0 / 80.0               # acima disso (raio < 80 m) e trecho de curva


# ------------------------------------------------------------------ util ---
def smooth_periodic(a, w):
    """Media movel circular (janela w amostras, impar)."""
    w = max(1, int(w) | 1)
    if w == 1:
        return a.copy()
    k = np.ones(w) / w
    pad = w // 2
    if a.ndim == 1:
        return np.convolve(np.concatenate([a[-pad:], a, a[:pad]]), k, mode="valid")
    return np.stack([smooth_periodic(a[:, j], w) for j in range(a.shape[1])], axis=1)


def gauss_periodic(a, sigma):
    r = int(math.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    if a.ndim == 1:
        return np.convolve(np.concatenate([a[-r:], a, a[:r]]), k, mode="valid")
    return np.stack([gauss_periodic(a[:, j], sigma) for j in range(a.shape[1])], axis=1)


def resample_closed(p, ds=DS):
    """Reamostra um laco fechado com espacamento uniforme."""
    q = np.vstack([p, p[:1]])
    seg = np.hypot(*np.diff(q, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    n = int(round(L / ds))
    si = np.linspace(0.0, L, n, endpoint=False)
    return np.stack([np.interp(si, s, q[:, 0]), np.interp(si, s, q[:, 1])], axis=1), L


def normals(p):
    t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    t /= np.hypot(t[:, 0], t[:, 1])[:, None]
    return np.stack([-t[:, 1], t[:, 0]], axis=1), t


def interp_periodic(vals, ok):
    """Preenche vals[~ok] interpolando linearmente (circular) entre os validos."""
    n = len(vals)
    idx = np.arange(n)
    good = idx[ok]
    if len(good) < 2:
        return vals.copy()
    xp = np.concatenate([good - n, good, good + n])
    fp = np.concatenate([vals[good]] * 3)
    out = vals.copy()
    out[~ok] = np.interp(idx[~ok], xp, fp)
    return out


def median_periodic(a, w):
    pad = w // 2
    ext = np.concatenate([a[-pad:], a, a[:pad]])
    return np.array([np.median(ext[i:i + w]) for i in range(len(a))])


# ------------------------------------------------------------- asfalto ---
class Asfalto:
    def __init__(self):
        meta = json.load(open(os.path.join(KART_DIR, "kartodromo.json"), encoding="utf-8"))
        m = meta["mascara"]
        self.res = m["res_m"]
        self.x0 = m["x0"]
        self.ytop = m["y_topo"]
        self.mask = np.array(Image.open(os.path.join(KART_DIR, m["arquivo"])).convert("L")) > 127
        self.h, self.w = self.mask.shape
        self.meta = meta

    def inside(self, x, y):
        c = np.floor((np.asarray(x) - self.x0) / self.res).astype(int)
        r = np.floor((self.ytop - np.asarray(y)) / self.res).astype(int)
        ok = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        out = np.zeros(np.shape(c), dtype=bool)
        out[ok] = self.mask[r[ok], c[ok]]
        return out

    def ray(self, p, d):
        """Distancia de cada ponto p (N,2) ate a borda do asfalto na direcao d
        (N,2). Devolve NaN se o raio nao sair do asfalto em RAY_MAX metros."""
        steps = np.arange(RAY_STEP, RAY_MAX + RAY_STEP, RAY_STEP)
        xs = p[:, 0:1] + d[:, 0:1] * steps[None, :]
        ys = p[:, 1:2] + d[:, 1:2] * steps[None, :]
        ins = self.inside(xs, ys)
        out = ~ins
        first = np.argmax(out, axis=1)
        dist = steps[first] - RAY_STEP / 2
        dist[~out.any(axis=1)] = np.nan
        start_in = self.inside(p[:, 0], p[:, 1])
        dist[~start_in] = np.nan
        return dist


# ---------------------------------------------------------- linha central ---
LARGURA_PADRAO = 8.0      # largura geral do projeto (m)


def _medir(asf, c):
    """Raios perpendiculares a linha c: deslocamento ate o meio do asfalto,
    largura e mascara de medicao valida (as duas bordas achadas, largura
    plausivel e sem salto em relacao aos vizinhos)."""
    nrm, _ = normals(gauss_periodic(c, 3.0))
    dl = asf.ray(c, nrm)
    dr = asf.ray(c, -nrm)
    w = dl + dr
    off = (dl - dr) / 2
    ok = np.isfinite(w) & (w >= LARGURA_MIN) & (w <= LARGURA_MAX)
    if ok.sum() > 10:
        w_med = median_periodic(np.where(ok, w, np.nanmedian(w[ok])), 21)
        o_med = median_periodic(np.where(ok, off, 0.0), 21)
        ok &= (np.abs(w - w_med) < 0.8) & (np.abs(off - o_med) < 0.6)
    return nrm, np.nan_to_num(off), np.nan_to_num(w), ok


def envelope_lateral(base, voltas):
    """Distribuicao lateral das voltas em torno da linha base: percentis 3 e 97
    do deslocamento em cada ponto."""
    nb, _ = normals(base)
    n = len(base)
    cols = [[] for _ in range(n)]
    for v in voltas:
        a = v.amostras()
        q = np.stack([a["x"], a["y"]], axis=1)
        j = ((q[:, None, :] - base[None, :, :]) ** 2).sum(-1).argmin(1)
        lat = ((q - base[j]) * nb[j]).sum(1)
        for jj, ll in zip(j, lat):
            cols[jj].append(ll)
    lo = np.array([np.percentile(c, 3) if len(c) >= 5 else np.nan for c in cols])
    hi = np.array([np.percentile(c, 97) if len(c) >= 5 else np.nan for c in cols])
    okv = np.isfinite(lo)
    return interp_periodic(np.nan_to_num(lo), okv), interp_periodic(np.nan_to_num(hi), okv)


def centralizar(asf, p0, voltas, iters=15, log=print):
    """Linha central C = B + n_B * d, ancorada na trajetoria media B do piloto.

    1. Prior do projeto: d centra a linha no asfalto do projeto (raios
       perpendiculares); nas bifurcacoes, d e a largura sao interpolados.
       Onde a propria trajetoria media esta fora do asfalto do projeto (pista
       construida diferente), o prior passa a ser o centro do envelope das
       voltas.
    2. Correcao minima: a pista (d +- meia largura) e deslocada so o necessario
       para conter o envelope lateral das voltas validas (percentis 3-97), com
       0,25 m de folga. Assim a geometria do projeto e mantida onde o GPS a
       confirma, e corrigida onde o kart real passou fora dela."""
    base, _ = resample_closed(gauss_periodic(p0, 2.0))
    nb, _ = normals(gauss_periodic(base, 3.0))
    n = len(base)
    lo, hi = envelope_lateral(base, voltas)
    env_c = gauss_periodic((lo + hi) / 2, 3.0)

    fora = ~asf.inside(base[:, 0], base[:, 1])
    fora = median_periodic(fora.astype(float), 7) > 0.5
    fora = smooth_periodic(fora.astype(float), 21) > 0.0       # expande 10 m (transicao)
    peso_z = gauss_periodic(fora.astype(float), 4.0)          # 0 = projeto, 1 = envelope

    d = np.zeros(n)
    for it in range(iters):
        c = base + nb * d[:, None]
        nrm, off, w, ok = _medir(asf, c)
        ok &= peso_z < 0.5
        proj = (nrm * nb).sum(1)          # normal de c -> normal de B
        d_proj = interp_periodic(d + off * proj, ok)
        d_new = gauss_periodic((1 - peso_z) * d_proj + peso_z * env_c, 2.0)
        delta = np.max(np.abs(d_new - d))
        d = d_new
        log(f"   prior do projeto, iteracao {it + 1:2d}: maior correcao {delta:.3f} m, "
            f"bordas do projeto medidas em {ok.mean() * 100:.0f}% da volta")
        if delta < 0.02:
            break

    c = base + nb * d[:, None]
    _, _, w, ok = _medir(asf, c)
    ok &= peso_z < 0.5
    largura = interp_periodic(w, ok)
    largura = smooth_periodic((1 - peso_z) * largura + peso_z * LARGURA_PADRAO, 9)
    d_proj = d.copy()

    # correcao minima para conter as voltas reais
    M = 0.25
    hw = largura / 2
    hw = np.maximum(hw, (hi - lo) / 2 + M)      # se o envelope for mais largo que a pista
    for _ in range(60):
        sobe = np.clip((hi + M) - (d + hw), 0, None)     # borda esquerda precisa ir mais a esquerda
        desce = np.clip((d - hw) - (lo - M), 0, None)    # borda direita precisa ir mais a direita
        d = gauss_periodic(d + sobe - desce, 1.5)
    resid = np.maximum((hi + M) - (d + hw), (d - hw) - (lo - M))
    desloc = d - d_proj
    log(f"   correcao para conter as voltas: deslocamento maximo {np.abs(desloc).max():.2f} m, "
        f"{(np.abs(desloc) > 0.5).sum() * DS:.0f} m da volta movidos mais de 0,5 m; "
        f"folga minima {-resid.max():.2f} m")
    largura = 2 * hw

    c, _ = resample_closed(base + nb * d[:, None])
    m = len(c)
    # reamostra os vetores auxiliares para o novo numero de pontos
    u = np.linspace(0, n, m, endpoint=False)
    largura = np.interp(u, np.arange(n), largura, period=n)
    divergiu = np.interp(u, np.arange(n), np.maximum(np.abs(desloc), peso_z * 9), period=n) > 1.0
    okm = np.interp(u, np.arange(n), ok.astype(float), period=n) > 0.5
    info = {"divergencia": divergiu, "bordas_ok": okm, "divergencia_m": float(divergiu.sum() * DS),
            "deslocamento_max_m": float(np.abs(desloc).max())}
    return c, largura, info


def curvatura(p):
    """Curvatura com sinal (positiva = esquerda) e azimute, por diferencas
    centrais numa linha suavizada (sigma 2,5 m)."""
    q = gauss_periodic(p, 2.5)
    d1 = (np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)) / (2 * DS)
    d2 = (np.roll(q, -1, axis=0) - 2 * q + np.roll(q, 1, axis=0)) / DS ** 2
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(d1[:, 0], d1[:, 1]) ** 3
    k = gauss_periodic(k, 1.5)
    rumo = np.arctan2(d1[:, 1], d1[:, 0])
    return k, rumo


def detectar_curvas(s, k, L):
    n = len(k)
    curva = np.abs(k) > KAPPA_CURVA
    sinal = np.sign(k)
    # gira o vetor para comecar num trecho reto
    i0 = int(np.argmin(np.abs(k)))
    order = np.roll(np.arange(n), -i0)
    segs = []
    cur = None
    for i in order:
        if curva[i]:
            if cur is not None and sinal[i] == cur["sinal"] and i == (cur["fim"] + 1) % n:
                cur["fim"] = i
            else:
                if cur is not None:
                    segs.append(cur)
                cur = {"ini": i, "fim": i, "sinal": sinal[i]}
        else:
            if cur is not None:
                segs.append(cur)
                cur = None
    if cur is not None:
        segs.append(cur)

    def idxs(sg):
        a, b = sg["ini"], sg["fim"]
        return np.arange(a, b + 1) if b >= a else np.concatenate([np.arange(a, n), np.arange(0, b + 1)])

    # junta curvas do mesmo lado separadas por menos de 6 m de "quase reta"
    merged = []
    for sg in segs:
        if merged and merged[-1]["sinal"] == sg["sinal"] and (sg["ini"] - merged[-1]["fim"]) % n <= 6:
            merged[-1]["fim"] = sg["fim"]
        else:
            merged.append(dict(sg))
    # separa curvas encadeadas do mesmo lado: dois picos de curvatura com um
    # vale entre eles abaixo de 75% do menor pico viram duas curvas
    ak = np.abs(k)
    split = []
    for sg in merged:
        ii = idxs(sg)
        prof = ak[ii]
        picos = [j for j in range(2, len(ii) - 2)
                 if prof[j] == prof[max(0, j - 8):j + 9].max() and prof[j] > 1.0 / 45.0]
        cortes = []
        for a_, b_ in zip(picos[:-1], picos[1:]):
            if b_ - a_ < 15:
                continue
            v = a_ + int(np.argmin(prof[a_:b_ + 1]))
            if prof[v] < 0.75 * min(prof[a_], prof[b_]):
                cortes.append(v)
        ini = 0
        for c_ in cortes + [len(ii) - 1]:
            fim = c_ if c_ != len(ii) - 1 else c_
            split.append({"ini": int(ii[ini]), "fim": int(ii[fim]), "sinal": sg["sinal"]})
            ini = c_ + 1
    merged = split
    out = []
    for sg in merged:
        ii = idxs(sg)
        defl = float(np.degrees(np.sum(k[ii]) * DS))
        if abs(defl) < 20 or len(ii) < 6:
            continue
        out.append({
            "s_inicio_m": float(s[ii[0]]),
            "s_fim_m": float(s[ii[-1]]),
            "arco_m": float(len(ii) * DS),
            "raio_min_m": float(1.0 / np.max(np.abs(k[ii]))),
            "raio_medio_m": float(len(ii) * DS / abs(np.sum(k[ii]) * DS)),
            "deflexao_deg": abs(defl),
            "sentido": "esquerda" if sg["sinal"] > 0 else "direita",
            "idx": ii,
        })
    out.sort(key=lambda c: c["s_inicio_m"])
    for j, c in enumerate(out, start=1):
        c["curva"] = j
    return out


def _trechos(s, flag):
    out, ini = [], None
    for i, f in enumerate(flag):
        if f and ini is None:
            ini = i
        if (not f or i == len(flag) - 1) and ini is not None:
            fim = i if f else i - 1
            out.append({"s_inicio_m": round(float(s[ini]), 1), "s_fim_m": round(float(s[fim]), 1),
                        "comprimento_m": round(float(s[fim] - s[ini] + DS), 1)})
            ini = None
    return out


def registrar_gps(asf, sessoes, validas, log=print):
    """Translacao de cada sessao que maximiza a fracao dos pontos GPS das voltas
    validas sobre o asfalto do projeto. Busca grossa (0,25 m) e fina (0,05 m);
    o resultado e o centro do plato de maximo (deslocamentos a menos de 0,2
    ponto percentual do melhor), o que centra as voltas no asfalto."""
    reg = {}
    for ses in sessoes:
        vs = [v for v in validas if v.sessao is ses]
        if not vs:
            continue
        q = np.vstack([np.stack([v.amostras()["x"], v.amostras()["y"]], axis=1) for v in vs])[::2]
        antes = float(asf.inside(q[:, 0], q[:, 1]).mean())
        cx, cy, passo, raio = 0.0, 0.0, 0.25, 5.0
        for _ in range(2):
            grade = [(float(asf.inside(q[:, 0] + dx, q[:, 1] + dy).mean()), dx, dy)
                     for dx in np.arange(cx - raio, cx + raio + 1e-9, passo)
                     for dy in np.arange(cy - raio, cy + raio + 1e-9, passo)]
            fmax = max(g[0] for g in grade)
            plato = np.array([(dx, dy) for f, dx, dy in grade if f >= fmax - 0.002])
            cx, cy = plato.mean(axis=0)
            passo, raio = 0.05, 0.6
        depois = float(asf.inside(q[:, 0] + cx, q[:, 1] + cy).mean())
        ses.deslocar(float(cx), float(cy))
        reg[os.path.basename(ses.path)] = {"sessao": ses.nome, "dx_m": round(float(cx), 3),
                                           "dy_m": round(float(cy), 3), "voltas": len(vs),
                                           "gps_no_asfalto_antes_pct": round(100 * antes, 2),
                                           "gps_no_asfalto_depois_pct": round(100 * depois, 2)}
        log(f"   sessao {ses.nome}: translacao ({cx:+.2f}, {cy:+.2f}) m, GPS sobre o asfalto do projeto "
            f"{100 * antes:.1f}% -> {100 * depois:.1f}% ({len(vs)} voltas)")
    with open(REGISTRO_JSON, "w", encoding="utf-8") as f:
        json.dump({"descricao": "Translacao aplicada ao GPS de cada sessao para casar com o asfalto do "
                                "Projeto Executivo (erro absoluto do GPS sem correcao diferencial).",
                   "sessoes": reg}, f, indent=1, ensure_ascii=False)
    return reg


def main():
    os.makedirs(PISTA_DIR, exist_ok=True)
    asf = Asfalto()
    print(f"[asfalto] {asf.w} x {asf.h} px, {asf.mask.sum() * asf.res ** 2:,.0f} m2 "
          f"(georreferenciamento: residuo mediano {asf.meta['residuo_eixo_t2_cm']['mediana']:.0f} cm)")

    sessoes = carregar_sessoes(aplicar_registro=False)
    validas = classificar_voltas(sessoes)
    print("[registro do GPS ao projeto]")
    reg = registrar_gps(asf, sessoes, validas)
    melhor = validas[0]
    print(f"[gps] {len(validas)} voltas validas; referencia inicial: {melhor.nome} ({melhor.tempo_s:.3f} s)")

    # trajetoria inicial: media das 10 voltas mais rapidas, alinhadas pela
    # fracao da distancia percorrida (todas comecam na linha do MyChron)
    paths = []
    for v in validas[:10]:
        a = v.amostras()
        p = np.stack([a["x"], a["y"]], axis=1)
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        u = np.linspace(0, 1, 800, endpoint=False)
        paths.append(np.stack([np.interp(u * d[-1], d, p[:, 0]), np.interp(u * d[-1], d, p[:, 1])], axis=1))
    # sessoes com a linha em outro ponto ficam fora da media inicial
    ref_start = np.median([pp[0] for pp in paths], axis=0)
    paths = [pp for pp in paths if np.hypot(*(pp[0] - ref_start)) < 15] or paths
    p0 = np.mean(paths, axis=0)
    print(f"[gps] trajetoria media de {len(paths)} voltas: {np.sum(np.hypot(*np.diff(np.vstack([p0, p0[:1]]), axis=0).T)):.1f} m")

    print("[centralizacao]")
    p, largura, info = centralizar(asf, p0, [v for v in validas if np.hypot(*(np.array(v.ponto_fim) - ref_start)) < 15])
    ok_borda = info["bordas_ok"]
    div = info["divergencia"]
    print(f"[divergencia projeto x construido] {info['divergencia_m']:.0f} m da volta seguem o GPS")

    # s = 0 na linha de cronometragem (mediana dos fechamentos de volta)
    fins = np.array([v.ponto_fim for v in validas])
    centro = np.median(fins, axis=0)
    fins = fins[np.hypot(*(fins - centro).T) < 15]
    linha = np.median(fins, axis=0)
    i0 = int(np.argmin(np.hypot(*(p - linha).T)))
    p = np.roll(p, -i0, axis=0)
    largura = np.roll(largura, -i0)
    ok_borda = np.roll(ok_borda, -i0)
    div = np.roll(div, -i0)
    m0 = len(p)
    p, L = resample_closed(p)
    n = len(p)
    largura = np.interp(np.linspace(0, m0, n, endpoint=False), np.arange(m0), largura)
    div = np.interp(np.linspace(0, m0, n, endpoint=False), np.arange(m0), div.astype(float)) > 0.5
    s = np.arange(n) * (L / n)
    print(f"[largada] linha de cronometragem do MyChron em ({linha[0]:.1f}, {linha[1]:.1f}); "
          f"{len(fins)} fechamentos de volta usados")

    k, rumo = curvatura(p)
    meia = np.clip(largura / 2, 3.6, 6.4)
    curvas = detectar_curvas(s, k, L)
    curva_de = -np.ones(n, dtype=int)
    for c in curvas:
        curva_de[c["idx"]] = c["curva"]

    # cota: altura do GPS ajustada a cota de projeto do Tracado 2 onde os dois coincidem
    t2 = []
    with open(T2_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t2.append((float(row["x_local_m"]), float(row["y_local_m"]), float(row["cota_m"])))
    t2 = np.array(t2)
    d2 = ((p[:, None, :] - t2[None, :, :2]) ** 2).sum(-1)
    jn = d2.argmin(1)
    dn = np.sqrt(d2[np.arange(n), jn])
    alt = np.zeros(n)
    cnt = np.zeros(n)
    for v in validas[:20]:
        a = v.amostras()
        q = np.stack([a["x"], a["y"]], axis=1)
        j = ((q[:, None, :] - p[None, :, :]) ** 2).sum(-1).argmin(1)
        np.add.at(alt, j, a["alt"])
        np.add.at(cnt, j, 1)
    alt = interp_periodic(np.where(cnt > 0, alt / np.maximum(cnt, 1), 0.0), cnt > 0)
    alt = gauss_periodic(alt, 8.0)
    comum = dn < 1.5
    cota = alt + (np.median(t2[jn[comum], 2] - alt[comum]) if comum.any() else 0.0)

    # ---- grava a linha central
    out_csv = os.path.join(PISTA_DIR, "tracado_piloto_linha_central.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["s_m", "x_local_m", "y_local_m", "cota_m", "azimute_deg", "curvatura_1_por_m", "raio_m",
                    "meia_largura_m", "curva", "utm_e", "utm_n", "fonte_bordas"])
        for i in range(n):
            az = (90.0 - math.degrees(rumo[i])) % 360.0
            raio = 1.0 / abs(k[i]) if abs(k[i]) > 1e-4 else 0.0
            w.writerow([f"{s[i]:.4f}", f"{p[i, 0]:.4f}", f"{p[i, 1]:.4f}", f"{cota[i]:.3f}", f"{az:.4f}",
                        f"{k[i]:.6f}", f"{raio:.3f}", f"{meia[i]:.4f}", f"{curva_de[i]:.4f}",
                        f"{p[i, 0] + UTM_E0:.4f}", f"{p[i, 1] + UTM_N0:.4f}",
                        "gps" if div[i] else "projeto"])
    out_curvas = os.path.join(PISTA_DIR, "tracado_piloto_curvas.csv")
    with open(out_curvas, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["curva", "s_inicio_m", "s_fim_m", "raio_min_m", "raio_medio_m", "deflexao_deg", "arco_m",
                    "sentido"])
        for c in curvas:
            w.writerow([c["curva"], f"{c['s_inicio_m']:.1f}", f"{c['s_fim_m']:.1f}", f"{c['raio_min_m']:.1f}",
                        f"{c['raio_medio_m']:.1f}", f"{c['deflexao_deg']:.1f}", f"{c['arco_m']:.1f}", c["sentido"]])

    # ---- conferencia
    # (1) eixos de projeto: distancia da linha reconstruida ao eixo oficial mais proximo
    eixo = np.vstack([np.array(e) for e in asf.meta["eixos_projeto_folha1"] if len(e) >= 2])
    seg_pts = []
    for e in asf.meta["eixos_projeto_folha1"]:
        e = np.array(e)
        for a_, b_ in zip(e[:-1], e[1:]):
            for f_ in np.linspace(0, 1, max(2, int(np.hypot(*(b_ - a_)) / 0.25)), endpoint=False):
                seg_pts.append(a_ + f_ * (b_ - a_))
    eixo = np.array(seg_pts)
    de = np.sqrt(((p[:, None, :] - eixo[None, :, :]) ** 2).sum(-1).min(1))
    perto = (de < 3.0) & ~div
    # (2) GPS de todas as voltas validas dentro dos limites
    nrm, _ = normals(p)
    dentro, total, n_abs = 0, 0, []
    for v in validas:
        a = v.amostras()
        q = np.stack([a["x"], a["y"]], axis=1)
        j = ((q[:, None, :] - p[None, :, :]) ** 2).sum(-1).argmin(1)
        nn = ((q - p[j]) * nrm[j]).sum(1)
        n_abs.append(np.abs(nn) - meia[j])
        dentro += int((np.abs(nn) <= meia[j] + 0.5).sum())
        total += len(q)
    n_abs = np.concatenate(n_abs)
    sentido = "anti-horario" if np.sum(k) * DS > 0 else "horario"
    val = {
        "comprimento_m": round(L, 2),
        "sentido": sentido,
        "curvas": len(curvas),
        "largura_m": {"min": round(float(largura.min()), 2), "mediana": round(float(np.median(largura)), 2),
                      "max": round(float(largura.max()), 2)},
        "bordas_medidas_no_asfalto_pct": round(float(ok_borda.mean() * 100), 1),
        "trecho_construido_diferente_do_projeto": _trechos(s, div),
        "eixo_projeto": {"pct_da_linha_a_menos_de_3m": round(float(perto.mean() * 100), 1),
                         "desvio_mediano_cm": round(float(np.median(de[perto]) * 100), 1),
                         "desvio_p95_cm": round(float(np.percentile(de[perto], 95) * 100), 1)},
        "gps_voltas_validas": len(validas),
        "registro_gps_m": {r["sessao"]: [r["dx_m"], r["dy_m"]] for r in reg.values()},
        "gps_pontos_dentro_da_pista_pct": round(100.0 * dentro / total, 2),
        "gps_maior_excursao_alem_da_borda_m": round(float(n_abs.max()), 2),
        "linha_largada_xy": [round(float(linha[0]), 2), round(float(linha[1]), 2)],
        "cota_m": {"min": round(float(cota.min()), 2), "max": round(float(cota.max()), 2)},
    }
    json.dump(val, open(os.path.join(PISTA_DIR, "tracado_piloto_validacao.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("[conferencia]", json.dumps(val, ensure_ascii=False, indent=1))
    for c in curvas:
        print(f"   curva {c['curva']:2d}: s {c['s_inicio_m']:6.1f}-{c['s_fim_m']:6.1f} m, raio min {c['raio_min_m']:5.1f} m,"
              f" medio {c['raio_medio_m']:5.1f} m, deflexao {c['deflexao_deg']:5.1f} graus, {c['sentido']}")

    _figura(asf, p, nrm, meia, curvas, eixo, validas, linha, val)
    print(f"[ok] {out_csv}")


def _figura(asf, p, nrm, meia, curvas, eixo, validas, linha, val):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    le = p + nrm * meia[:, None]
    re = p - nrm * meia[:, None]
    ext = [asf.x0, asf.x0 + asf.w * asf.res, asf.ytop - asf.h * asf.res, asf.ytop]
    fig, axs = plt.subplots(1, 2, figsize=(18, 10), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax in axs:
        ax.imshow(asf.mask, extent=ext, cmap="Greys", vmin=0, vmax=2.2, interpolation="nearest")
        ax.set_aspect("equal")
    ax = axs[0]
    ax.plot(eixo[:, 0], eixo[:, 1], ",", color="#2563eb", alpha=0.6)
    ax.plot(*np.vstack([le, le[:1]]).T, color="k", lw=0.8)
    ax.plot(*np.vstack([re, re[:1]]).T, color="k", lw=0.8)
    ax.plot(*np.vstack([p, p[:1]]).T, color="#dc2626", lw=1.2, label="linha central reconstruída")
    b = validas[0].amostras()
    ax.plot(b["x"], b["y"], color="#16a34a", lw=0.8, label=f"melhor volta do piloto ({validas[0].tempo_s:.3f} s)")
    ax.plot([], [], ".", color="#2563eb", label="eixos do projeto (folha 1)")
    ax.plot(*linha, "k*", ms=12, label="linha de cronometragem (MyChron)")
    for c in curvas:
        i = c["idx"][len(c["idx"]) // 2]
        side = -1 if c["sentido"] == "esquerda" else 1
        q = p[i] + nrm[i] * side * (meia[i] + 6)
        ax.text(q[0], q[1], str(c["curva"]), ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="circle", fc="white", ec="k", lw=0.6))
    i = 20
    ax.annotate("", xy=p[i + 15], xytext=p[i], arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2))
    ax.set_xlim(-45, 160)
    ax.set_ylim(-125, 175)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Traçado do piloto: {val['comprimento_m']:.1f} m, {val['curvas']} curvas, sentido {val['sentido']}")
    ax.grid(alpha=0.2)
    ax = axs[1]
    for v in validas:
        a = v.amostras()
        ax.plot(a["x"], a["y"], color="#16a34a", lw=0.3, alpha=0.5)
    ax.plot(*np.vstack([le, le[:1]]).T, color="k", lw=0.8)
    ax.plot(*np.vstack([re, re[:1]]).T, color="k", lw=0.8)
    ax.set_xlim(-45, 160)
    ax.set_ylim(-125, 175)
    ax.set_title(f"{val['gps_voltas_validas']} voltas válidas: {val['gps_pontos_dentro_da_pista_pct']:.1f}% "
                 f"dos pontos GPS dentro dos limites (+0,5 m)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(PISTA_DIR, "tracado_piloto_validacao.png"), dpi=110)


if __name__ == "__main__":
    main()
