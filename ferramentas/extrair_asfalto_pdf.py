"""
Extrai do Projeto Executivo - Geometria (PDF vetorial, 52 folhas) a malha
asfaltada completa do kartodromo e os eixos de projeto, ja no sistema local da
pista. Roda uma vez; o resultado fica em data/kartodromo/ e o simulador nao
precisa do PDF.

O PDF preserva as camadas do CAD:
    'pista'               -> preenchimento do asfalto (todos os ramais)
    'F1_TRACK_CENTRELINE' -> eixo do tracado da folha
    'F-HZ-EIXO'           -> eixos de projeto (folha 1: todos os ramais)

Georreferenciamento: a folha 12 (planta do Tracado 2) traz o eixo do Tracado 2,
que ja temos no sistema local (data/pista/tracado2_linha_central.csv, conferido
contra o projeto). Um ajuste de similaridade (escala, rotacao e translacao) por
ICP leva as coordenadas da folha para o sistema local. As outras folhas tem o
mesmo desenho apenas deslocado na pagina; o deslocamento sai da caixa
envolvente da camada 'pista'.

Requer PyMuPDF (pip install pymupdf). Uso:
    python ferramentas/extrair_asfalto_pdf.py ~/Downloads/Geometria-Kartódromo.pdf
"""

import csv
import json
import os
import sys

import numpy as np
import fitz  # PyMuPDF
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "kartodromo")
T2_CSV = os.path.join(ROOT, "data", "pista", "tracado2_linha_central.csv")
RES_M = 0.10            # resolucao da mascara do asfalto (m por pixel)
FOLHA_GEOREF = 12       # planta do Tracado 2
FOLHA_EIXOS = 1         # planta geral com os eixos de todos os ramais


def _bezier(p0, p1, p2, p3, n=8):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def _items_to_polylines(d):
    out, cur = [], []
    for it in d["items"]:
        if it[0] == "l":
            a = np.array([[it[1].x, it[1].y], [it[2].x, it[2].y]])
        elif it[0] == "c":
            a = _bezier(*[np.array([q.x, q.y]) for q in it[1:5]])
        elif it[0] == "re":
            r = it[1]
            a = np.array([[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1], [r.x0, r.y0]])
        elif it[0] == "qu":
            q = it[1]
            a = np.array([[q.ul.x, q.ul.y], [q.ur.x, q.ur.y], [q.lr.x, q.lr.y], [q.ll.x, q.ll.y], [q.ul.x, q.ul.y]])
        else:
            continue
        if cur and np.allclose(cur[-1][-1], a[0], atol=1e-3):
            cur.append(a[1:])
        else:
            if cur:
                out.append(np.vstack(cur))
            cur = [a]
    if cur:
        out.append(np.vstack(cur))
    return out


_DRAWINGS = {}


def _drawings(page):
    if page.number not in _DRAWINGS:
        _DRAWINGS[page.number] = page.get_drawings()
    return _DRAWINGS[page.number]


def _layer(page, name, kind=None):
    res = []
    for d in _drawings(page):
        if d.get("layer") == name and (kind is None or d["type"] == kind):
            res.append(d)
    return res


_BBOX = {}


def _pista_bbox(page):
    if page.number in _BBOX:
        return _BBOX[page.number]
    bb = None
    for d in _layer(page, "pista"):
        bb = d["rect"] if bb is None else bb | d["rect"]
    _BBOX[page.number] = bb
    return bb


def _nearest(a, b):
    """Distancia de cada ponto de a ao ponto mais proximo de b (em blocos)."""
    dist = np.empty(len(a))
    idx = np.empty(len(a), dtype=int)
    for k in range(0, len(a), 500):
        d2 = ((a[k:k + 500, None, :] - b[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        idx[k:k + 500] = j
        dist[k:k + 500] = np.sqrt(d2[np.arange(len(j)), j])
    return dist, idx


def main(pdf_path):
    os.makedirs(OUT_DIR, exist_ok=True)
    doc = fitz.open(pdf_path)
    pg_ref = doc[FOLHA_GEOREF - 1]

    # eixo do Tracado 2 na folha 12 (unidades da pagina, y para baixo)
    eixo_pg = np.vstack([p for d in _layer(pg_ref, "F1_TRACK_CENTRELINE", "s") for p in _items_to_polylines(d)])
    P = eixo_pg * np.array([1.0, -1.0])

    t2 = []
    with open(T2_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t2.append((float(row["x_local_m"]), float(row["y_local_m"])))
    t2 = np.array(t2)
    seg = np.diff(np.vstack([t2, t2[:1]]), axis=0)
    dense = np.vstack([t2 + f * seg for f in np.linspace(0, 1, 5, endpoint=False)])

    # busca grossa de rotacao com a escala nominal 1:750, depois ICP
    sub = P[:: max(1, len(P) // 800)]
    s0 = 0.0254 / 72 * 750
    best = None
    for ang in np.radians(np.arange(-180, 180, 2.0)):
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        for sc in (s0 * 0.8, s0 * 0.9, s0, s0 * 1.1):
            Q = sc * sub[::4] @ R.T
            Q += dense.mean(0) - Q.mean(0)
            med = float(np.median(_nearest(Q, dense[::4])[0]))
            if best is None or med < best[0]:
                best = (med, ang, sc)
    _, ang, s = best
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    t = dense.mean(0) - (s * sub @ R.T).mean(0)
    for _ in range(80):
        Q = s * sub @ R.T + t
        d, j = _nearest(Q, dense)
        keep = d < max(0.5, 3 * np.median(d))
        A, B = sub[keep], dense[j[keep]]
        ma, mb = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((A - ma).T @ (B - mb))
        Rm = (U @ Vt).T
        if np.linalg.det(Rm) < 0:
            Vt[-1] *= -1
            Rm = (U @ Vt).T
        s = S.sum() / ((A - ma) ** 2).sum()
        R = Rm
        t = mb - s * ma @ R.T
    d_all, _ = _nearest(s * P @ R.T + t, dense)
    ang = float(np.arctan2(R[1, 0], R[0, 0]))
    print(f"[georref] folha {FOLHA_GEOREF}: escala 1:{s / (0.0254 / 72):.1f}, rotacao {np.degrees(ang):.3f} graus, "
          f"residuo mediano {np.median(d_all) * 100:.1f} cm, p95 {np.percentile(d_all, 95) * 100:.1f} cm, "
          f"max {d_all.max() * 100:.1f} cm ({len(P)} pontos do eixo)")

    bb_ref = _pista_bbox(pg_ref)

    def to_local(pts_page, page):
        bb = _pista_bbox(page)
        q = np.asarray(pts_page, dtype=np.float64) + np.array([bb_ref.x0 - bb.x0, bb_ref.y0 - bb.y0])
        q = q * np.array([1.0, -1.0])
        return s * q @ R.T + t

    # mascara do asfalto
    polys = []
    for d in _layer(pg_ref, "pista"):
        for p in _items_to_polylines(d):
            if len(p) >= 3:
                polys.append(to_local(p, pg_ref))
    allp = np.vstack(polys)
    x0, y0 = np.floor(allp.min(0)) - 3
    x1, y1 = np.ceil(allp.max(0)) + 3
    W, H = int(round((x1 - x0) / RES_M)), int(round((y1 - y0) / RES_M))
    img = Image.new("L", (W, H), 0)
    dw = ImageDraw.Draw(img)
    for q in polys:
        dw.polygon([((x - x0) / RES_M, (y1 - y) / RES_M) for x, y in q], fill=255)
    mask = np.array(img) > 127
    # fecha as frestas finas da hachura (fechamento morfologico de ~0,3 m)
    mask = _close(mask, 3)
    Image.fromarray((mask * 255).astype(np.uint8)).convert("1").save(os.path.join(OUT_DIR, "asfalto.png"))
    print(f"[asfalto] {W} x {H} px a {RES_M} m/px, area pavimentada {mask.sum() * RES_M ** 2:,.0f} m2")

    # eixos de projeto de todos os ramais (folha 1) e eixo do T2 (folha 12)
    pg_e = doc[FOLHA_EIXOS - 1]
    eixos = []
    for d in _layer(pg_e, "F-HZ-EIXO", "s"):
        for p in _items_to_polylines(d):
            eixos.append(np.round(to_local(p, pg_e), 3).tolist())

    meta = {
        "fonte": os.path.basename(pdf_path),
        "folha_georreferenciamento": FOLHA_GEOREF,
        "escala_m_por_pt": s,
        "escala_1_para": s / (0.0254 / 72),
        "rotacao_graus": float(np.degrees(ang)),
        "translacao_m": [float(t[0]), float(t[1])],
        "residuo_eixo_t2_cm": {"mediana": float(np.median(d_all) * 100),
                               "p95": float(np.percentile(d_all, 95) * 100),
                               "max": float(d_all.max() * 100)},
        "mascara": {"arquivo": "asfalto.png", "res_m": RES_M, "x0": float(x0), "y_topo": float(y1),
                    "largura_px": W, "altura_px": H},
        "eixos_projeto_folha1": eixos,
    }
    with open(os.path.join(OUT_DIR, "kartodromo.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(f"[ok] {OUT_DIR}/asfalto.png e kartodromo.json ({len(eixos)} trechos de eixo)")


def _shift_or(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def _close(m, r):
    dil = _shift_or(m, r)
    return ~_shift_or(~dil, r)


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads/Geometria-Kartódromo.pdf"))
