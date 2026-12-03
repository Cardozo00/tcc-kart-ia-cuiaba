"""
Pista: o traçado que o piloto corre no Kartódromo Internacional de Cuiabá –
Parque Novo Mato Grosso (761,9 m, 8 curvas, sentido anti-horário).
Reconstruído por ferramentas/construir_tracado_piloto.py a partir do asfalto do
Projeto Executivo (PDF vetorial) e do GPS de 49 voltas do MyChron do piloto.

(O arquivo data/pista/tracado2_linha_central.csv, do Traçado 2 do projeto, não
é uma pista do simulador: as ferramentas o usam para georreferenciar o PDF.)

Sistema de coordenadas local, em metros:
    x = E - 597560,396   (para Leste)
    y = N - 8290903,961  (para Norte)
UTM fuso 21 Sul (SIRGAS 2000, EPSG:31981). s = 0 é a linha de largada, na reta
principal, e s cresce no sentido de corrida.

Convenção de sinais: rumo medido a partir do Leste no sentido anti-horário;
curvatura positiva = curva à esquerda, negativa = curva à direita; deslocamento
lateral n positivo = à esquerda da linha central.
"""

import csv
import math
import os

import numpy as np


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pista")

UTM_E0 = 597560.396
UTM_N0 = 8290903.961
ACOSTAMENTO_M = 1.8


class Track:
    """Linha central densa (1 ponto por metro) com largura e curvatura."""

    def __init__(self, key, name, desc, centerline_csv, curves_csv=None, sentido="horário"):
        self.key = key
        self.name = name
        self.desc = desc
        self.sentido = sentido

        pts, s, half_w, kappa = [], [], [], []
        with open(centerline_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = (float(row["x_local_m"]), float(row["y_local_m"]))
                # o CSV repete alguns pontos (ds = 0) nas emendas reta/arco
                if pts and math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) < 1e-6:
                    continue
                pts.append(p)
                half_w.append(float(row["meia_largura_m"]))
                kappa.append(float(row["curvatura_1_por_m"]))

        self.pts = np.array(pts, dtype=np.float64)
        self.n = len(self.pts)
        self.half_w = np.array(half_w, dtype=np.float64)
        self.kappa = np.array(kappa, dtype=np.float64)

        # segmentos em loop fechado (o ultimo liga de volta ao primeiro ponto)
        nxt = np.roll(self.pts, -1, axis=0)
        self.seg_vec = nxt - self.pts
        self.seg_len = np.hypot(self.seg_vec[:, 0], self.seg_vec[:, 1])
        self.seg_len2 = self.seg_len ** 2
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len[:-1])])
        self.length = float(self.s[-1] + self.seg_len[-1])
        self.tangent = np.arctan2(self.seg_vec[:, 1], self.seg_vec[:, 0])

        # bordas da pista e do acostamento (normal media nos vertices)
        prev = np.roll(self.seg_vec, 1, axis=0)
        t = self.seg_vec / self.seg_len[:, None] + prev / np.hypot(prev[:, 0], prev[:, 1])[:, None]
        t /= np.hypot(t[:, 0], t[:, 1])[:, None]
        normal = np.stack([-t[:, 1], t[:, 0]], axis=1)  # aponta para a esquerda
        self.left_edge = self.pts + normal * self.half_w[:, None]
        self.right_edge = self.pts - normal * self.half_w[:, None]
        self.left_shoulder = self.pts + normal * (self.half_w + ACOSTAMENTO_M)[:, None]
        self.right_shoulder = self.pts - normal * (self.half_w + ACOSTAMENTO_M)[:, None]
        self.normal = normal

        self.curves = []
        if curves_csv and os.path.exists(curves_csv):
            with open(curves_csv, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.curves.append({
                        "numero": int(row["curva"]),
                        "s_inicio": float(row["s_inicio_m"]),
                        "s_fim": float(row["s_fim_m"]),
                        "raio_m": float(row["raio_min_m"]),
                        "deflexao_deg": float(row["deflexao_deg"]),
                        "sentido": row["sentido"],
                    })

        self.bbox = (
            float(min(self.left_shoulder[:, 0].min(), self.right_shoulder[:, 0].min())),
            float(min(self.left_shoulder[:, 1].min(), self.right_shoulder[:, 1].min())),
            float(max(self.left_shoulder[:, 0].max(), self.right_shoulder[:, 0].max())),
            float(max(self.left_shoulder[:, 1].max(), self.right_shoulder[:, 1].max())),
        )

    # -- consultas por distancia ao longo da pista ---------------------------
    def kappa_at(self, s):
        return np.interp(np.mod(s, self.length), self.s, self.kappa, period=self.length)

    def half_width_at(self, s):
        return np.interp(np.mod(s, self.length), self.s, self.half_w, period=self.length)

    def pos_at(self, s):
        s = np.mod(np.asarray(s, dtype=np.float64), self.length)
        i = np.searchsorted(self.s, s, side="right") - 1
        i = np.clip(i, 0, self.n - 1)
        t = (s - self.s[i]) / self.seg_len[i]
        return self.pts[i] + self.seg_vec[i] * t[..., None]

    def wrap_ds(self, ds):
        """Diferenca de s levada para (-L/2, L/2]."""
        L = self.length
        return (ds + L / 2) % L - L / 2

    # -- projecao de um ponto (x, y) na linha central ------------------------
    def project(self, x, y, hint=None, back=6, fwd=24):
        """Retorna (indice do segmento, s, n). Com `hint`, busca so numa janela
        local em volta do ultimo indice conhecido (o kart anda no maximo ~1,3 m
        por passo); sem `hint`, busca na pista inteira."""
        if hint is None:
            idx = np.arange(self.n)
        else:
            idx = (hint + np.arange(-back, fwd)) % self.n
        a = self.pts[idx]
        d = self.seg_vec[idx]
        px, py = x - a[:, 0], y - a[:, 1]
        t = np.clip((px * d[:, 0] + py * d[:, 1]) / self.seg_len2[idx], 0.0, 1.0)
        ex, ey = px - t * d[:, 0], py - t * d[:, 1]
        j = int(np.argmin(ex * ex + ey * ey))
        i = int(idx[j])
        s = float(self.s[i] + t[j] * self.seg_len[i])
        n = float((d[j, 0] * py[j] - d[j, 1] * px[j]) / self.seg_len[i])
        return i, s, n


def _cuiaba_piloto():
    return Track(
        key="cuiaba_piloto",
        name="Kartódromo de Cuiabá – Traçado do piloto",
        desc="O traçado que o piloto corre: 762 m, 8 curvas, anti-horário. Projeto executivo + GPS do MyChron.",
        centerline_csv=os.path.join(DATA_DIR, "tracado_piloto_linha_central.csv"),
        curves_csv=os.path.join(DATA_DIR, "tracado_piloto_curvas.csv"),
        sentido="anti-horário",
    )


DEFAULT_TRACK = "cuiaba_piloto"
_FACTORIES = {"cuiaba_piloto": _cuiaba_piloto}
_CACHE = {}


def get_track(key):
    if key not in _FACTORIES:
        raise KeyError(f"Pista desconhecida: {key}. Disponiveis: {list(_FACTORIES)}")
    if key not in _CACHE:
        _CACHE[key] = _FACTORIES[key]()
    return _CACHE[key]
