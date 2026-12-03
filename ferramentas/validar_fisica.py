"""
Validacao da fisica do kart com telemetria que NAO foi usada na calibracao.

A calibracao (importar_telemetria.py) usa so as sessoes 0514, 0515 e 0516.
Aqui o modelo e testado na sessao 0517 (18 voltas validas, que inclui a melhor
volta do piloto):

1. Velocidade e tempos: sobre a trajetoria REAL de cada volta (o GPS do
   piloto), calcula o perfil de velocidade de um piloto perfeito com a fisica
   do simulador (curva no limite do circulo de atrito, motor a plena carga,
   frenagem maxima, resistencias). Se a fisica estiver certa, esse limite fica
   logo acima do que o piloto real fez: proximo nas melhores voltas, sem
   ficar muito mais rapido.
2. Velocidade minima de cada curva e maxima no fim da reta: previsto x medido.
3. Aceleracao: envelope medido a plena carga (percentil 95 por faixa de
   velocidade) x aceleracao liquida do modelo.
4. Frenagem: desaceleracao sustentada medida (0,5 s, percentil 90) x
   capacidade do modelo (freio + resistencias).

O mesmo teste e feito com o modelo anterior (picos p99, freio com as
resistencias contadas duas vezes) para mostrar o efeito das correcoes.

Saidas: data/telemetria/validacao_fisica.json e exports/validacao_fisica.png

Uso:
    python ferramentas/validar_fisica.py
"""

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fisica import ModeloKart, G  # noqa: E402
from tracks import get_track, DEFAULT_TRACK  # noqa: E402
from vehicles import VEHICLES, DEFAULT_VEHICLE  # noqa: E402
from importar_telemetria import (  # noqa: E402
    recortar_voltas, dinamica_volta, SESSOES_CALIBRACAO, JANELA_SUSTENTADA_S, TAXA_HZ,
)

DS = 0.5          # m, passo da trajetoria


class ModeloAnterior(ModeloKart):
    """Reproducao do modelo usado antes desta revisao: mu = picos (p99),
    curva de aceleracao liquida sem resistencias a parte (o arrasto so era
    aplicado com o pe fora) e freio = desaceleracao total medida com rolamento
    e arrasto somados de novo por cima."""
    TABELA = [(0, 2.861), (12, 2.861), (13, 2.826), (14, 2.754), (15, 2.677), (16, 2.595), (17, 2.508),
              (18, 2.415), (19, 2.317), (20, 2.214), (21, 2.106), (22, 1.992), (23, 1.873), (24, 1.748),
              (25, 1.618), (26, 1.483), (27, 1.343), (28, 1.197), (28.35, 1.146), (29.85, 0.0)]

    def __init__(self):
        super().__init__({"mu": 1.935, "mu_esquerda": 1.935, "mu_direita": 1.637, "brake_max": 6.777,
                          "v_max": 29.85, "rolamento": 0.3, "arrasto_c2": 0.0015})
        self._tv = np.array([p[0] for p in self.TABELA], dtype=float)
        self._ta = np.array([p[1] for p in self.TABELA], dtype=float)

    def motor(self, v):
        # a plena carga o modelo antigo dava a aceleracao liquida sem resistencia
        return float(np.interp(v, self._tv, self._ta)) + self.resistencia(v)


def _gauss_periodico(a, sigma):
    r = int(math.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.concatenate([a[-r:], a, a[:r]]), k, mode="valid")


def trajetoria(x, y, din):
    """Reamostra a trajetoria do GPS a cada DS metros. A curvatura vem da taxa
    de guinada medida (kappa = psi'/v = a_lat / v^2), com a mesma suavizacao
    usada na calibracao: derivar a posicao do GPS duas vezes gera picos falsos
    de curvatura (ate 5 g implicitos)."""
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    u = np.arange(0.0, d[-1], DS)
    k_amostra = din["alat"] / np.maximum(din["v"], 1.0) ** 2
    k = _gauss_periodico(np.interp(u, d, k_amostra), 1.0 / DS)
    return d, u, k


def analisar_volta(v, tr, modelos, setores):
    ses, m = v["_ses"], v["mascara"]
    x, y = ses.x[m], ses.y[m]
    t = ses.t[m] - v["t_ini"]
    din = dinamica_volta(v)
    s_trk = np.concatenate([[0.0], np.cumsum(tr.wrap_ds(np.diff(v["_s"][m])))]) + v["_s"][m][0]
    s_trk = s_trk - s_trk[0] + tr.wrap_ds(v["_s"][m][0])
    d, u, k = trajetoria(x, y, din)
    v_med = np.interp(u, d, din["v"])
    t_med_u = np.interp(u, d, t)
    # limites de setor e das curvas na trajetoria do piloto (via s da pista)
    s_u = np.interp(u, d, np.maximum.accumulate(s_trk))
    out = {"sessao": v["sessao"], "tempo_s": v["tempo_s"], "u": u, "v_med": v_med, "s_u": s_u, "pred": {}}
    lims = list(setores) + [tr.length]
    out["setores_med"] = [float(np.interp(b, s_u, t_med_u) - np.interp(a, s_u, t_med_u))
                          for a, b in zip(lims[:-1], lims[1:])]
    for nome, mod in modelos.items():
        vp = mod.perfil_limite(k, DS)
        dt = DS / vp
        tcum = np.concatenate([[0.0], np.cumsum(dt[:-1])])
        out["pred"][nome] = {
            "v": vp,
            "tempo_s": float(dt.sum()),
            "setores": [float(np.interp(b, s_u, tcum) - np.interp(a, s_u, tcum)) for a, b in zip(lims[:-1], lims[1:])],
            "curvas_vmin": [float(vp[(s_u >= c["s_inicio"]) & (s_u <= c["s_fim"])].min()) for c in tr.curves],
            "vmax_reta": float(vp[(s_u > 20) & (s_u < 110)].max()),
        }
    out["curvas_vmin_med"] = [float(v_med[(s_u >= c["s_inicio"]) & (s_u <= c["s_fim"])].min()) for c in tr.curves]
    out["vmax_reta_med"] = float(v_med[(s_u > 20) & (s_u < 110)].max())
    out["din"] = din
    return out


def capacidade(mod, din):
    """Aceleracao liquida maxima e desaceleracao maxima do modelo nas
    velocidades e aceleracoes laterais medidas."""
    acc, dec = [], []
    for vv, al in zip(din["v"], din["alat"]):
        mu = mod.mu_g(al)
        pneu = math.sqrt(max(mu ** 2 - al ** 2, 0.0))
        acc.append(min(mod.motor(vv), pneu) - mod.resistencia(vv))
        dec.append(min(mod.freio, pneu) + mod.resistencia(vv))
    return np.array(acc), np.array(dec)


def avaliar(res, nome, mod, w):
    """Metricas de validacao de um modelo sobre as voltas analisadas."""
    melhor = min(res, key=lambda r: r["tempo_s"])
    top5 = sorted(res, key=lambda r: r["tempo_s"])[:5]
    # (1) tempo de volta e setores
    erros_volta = [100 * (r["pred"][nome]["tempo_s"] - r["tempo_s"]) / r["tempo_s"] for r in res]
    erros_top5 = [100 * (r["pred"][nome]["tempo_s"] - r["tempo_s"]) / r["tempo_s"] for r in top5]
    set_err = np.array([[100 * (p - m_) / m_ for p, m_ in zip(r["pred"][nome]["setores"], r["setores_med"])]
                        for r in top5])
    # (2) velocidades minimas nas curvas e maxima na reta (5 melhores voltas)
    dv_curvas = np.array([[3.6 * (p - m_) for p, m_ in zip(r["pred"][nome]["curvas_vmin"], r["curvas_vmin_med"])]
                          for r in top5])
    dv_reta = [3.6 * (r["pred"][nome]["vmax_reta"] - r["vmax_reta_med"]) for r in top5]
    # (3) aceleracao: envelope medido (p95 por faixa) x modelo, so com a_lon > 0
    acc_bins = []
    allv = np.concatenate([r["din"]["v"] for r in res])
    alon = np.concatenate([r["din"]["alon"] for r in res])
    alat = np.concatenate([r["din"]["alat"] for r in res])
    cap_acc, cap_dec = capacidade(mod, {"v": allv, "alat": alat})
    for lo in np.arange(14.0, 30.0, 1.0):
        sel = (allv >= lo) & (allv < lo + 1) & (np.abs(alat) < 0.6 * G)
        if sel.sum() >= 60:
            acc_bins.append((lo + 0.5, float(np.percentile(alon[sel], 95)), float(np.median(cap_acc[sel]))))
    acc_bins = np.array(acc_bins)
    acc_err = float(np.mean(acc_bins[:, 2] - acc_bins[:, 1]))
    acc_mae = float(np.mean(np.abs(acc_bins[:, 2] - acc_bins[:, 1])))
    # (4) frenagem: em cada frenagem, a desaceleracao mantida por 0,5 s
    # medida x a capacidade do modelo no mesmo instante (mesma velocidade e
    # mesma aceleracao lateral). Razao ~1 nas frenagens mais fortes = o
    # modelo freia como o kart real; >1 = o modelo freia mais.
    razoes, med_fr, mod_fr = [], [], []
    for r in res:
        dn = r["din"]
        dec = -dn["alon"]
        _, cd = capacidade(mod, dn)
        acima = dec > 2.5
        bordas = np.flatnonzero(np.diff(np.r_[0, acima.astype(int), 0]))
        for a_, b_ in zip(bordas[::2], bordas[1::2]):
            if b_ - a_ < w:
                continue
            jan = np.lib.stride_tricks.sliding_window_view(dec[a_:b_], w).min(axis=1)
            j = int(np.argmax(jan))
            cap = float(np.mean(cd[a_ + j:a_ + j + w]))
            med_fr.append(float(jan[j]))
            mod_fr.append(cap)
            razoes.append(cap / float(jan[j]))
    razoes = np.array(razoes)
    forte = np.array(med_fr) >= np.percentile(med_fr, 75)       # 25% frenagens mais fortes
    fr_med = float(np.mean(np.array(med_fr)[forte]))
    fr_mod = float(np.mean(np.array(mod_fr)[forte]))
    return {
        "tempo_volta_erro_pct": {"media_todas": round(float(np.mean(erros_volta)), 2),
                                 "media_5_melhores": round(float(np.mean(erros_top5)), 2),
                                 "melhor_volta": round(100 * (melhor["pred"][nome]["tempo_s"] - melhor["tempo_s"])
                                                       / melhor["tempo_s"], 2)},
        "melhor_volta": {"medido_s": round(melhor["tempo_s"], 3),
                         "previsto_s": round(melhor["pred"][nome]["tempo_s"], 3),
                         "setores_medidos_s": [round(x, 3) for x in melhor["setores_med"]],
                         "setores_previstos_s": [round(x, 3) for x in melhor["pred"][nome]["setores"]]},
        "setores_erro_pct_5_melhores": [round(float(x), 2) for x in set_err.mean(axis=0)],
        "vmin_curvas_erro_kmh_5_melhores": [round(float(x), 1) for x in dv_curvas.mean(axis=0)],
        "vmin_curvas_erro_medio_kmh": round(float(dv_curvas.mean()), 1),
        "vmax_reta_erro_kmh": round(float(np.mean(dv_reta)), 1),
        "aceleracao": {"erro_medio_m_s2": round(acc_err, 3), "erro_abs_medio_m_s2": round(acc_mae, 3),
                       "faixas": [[round(a * 3.6, 0), round(b, 2), round(c, 2)] for a, b, c in acc_bins]},
        "frenagem_25pct_mais_fortes_m_s2": {"medida": round(fr_med, 2), "modelo": round(fr_mod, 2),
                                            "erro_pct": round(100 * (fr_mod - fr_med) / fr_med, 1),
                                            "eventos": int(forte.sum())},
        "frenagem_razao_modelo_medido": {"mediana_todas": round(float(np.median(razoes)), 3),
                                         "media_25pct_mais_fortes": round(float(np.mean(razoes[forte])), 3)},
    }


def imprimir(nome, r_):
    mv = r_["melhor_volta"]
    print(f"\n== modelo {nome} ==")
    print(f"  tempo de volta previsto na trajetoria do piloto: erro {r_['tempo_volta_erro_pct']['media_5_melhores']:+.2f}% "
          f"(5 melhores), {r_['tempo_volta_erro_pct']['media_todas']:+.2f}% (todas); melhor volta "
          f"{mv['medido_s']:.3f} s medida x {mv['previsto_s']:.3f} s prevista")
    print(f"  setores (5 melhores): erro {r_['setores_erro_pct_5_melhores']} %")
    print(f"  velocidade minima nas curvas: erro medio {r_['vmin_curvas_erro_medio_kmh']:+.1f} km/h "
          f"{r_['vmin_curvas_erro_kmh_5_melhores']}")
    print(f"  velocidade maxima na reta: erro {r_['vmax_reta_erro_kmh']:+.1f} km/h")
    print(f"  aceleracao a plena carga: erro medio {r_['aceleracao']['erro_medio_m_s2']:+.2f} m/s2 "
          f"(abs {r_['aceleracao']['erro_abs_medio_m_s2']:.2f})")
    fr = r_["frenagem_25pct_mais_fortes_m_s2"]
    print(f"  frenagem (25% mais fortes, {fr['eventos']} eventos): medida {fr['medida']:.2f} x capacidade do modelo "
          f"{fr['modelo']:.2f} m/s2 ({fr['erro_pct']:+.1f}%)")


def veiculo_de_calibracao(cal):
    return {"mu": cal["mu"], "mu_esquerda": cal["mu_esquerda"], "mu_direita": cal["mu_direita"],
            "brake_max": cal["brake_max"], "v_max": cal["v_max"],
            "rolamento": cal["rolamento"], "arrasto_c2": cal["arrasto_c2"],
            "curva_motor": [tuple(p) for p in cal["curva_motor"]]}


def validacao_cruzada(tr, sessoes, validas, setores, w):
    """Cada sessao com voltas suficientes fica de fora uma vez: a fisica e
    recalibrada com as outras e avaliada nela."""
    from importar_telemetria import calibrar
    linhas = []
    nomes = sorted({v["sessao"] for v in validas})
    for fora in nomes:
        vs_fora = [v for v in validas if v["sessao"] == fora]
        if len(vs_fora) < 8:
            continue
        dentro = [v for v in validas if v["sessao"] != fora]
        cal = calibrar([dinamica_volta(v) for v in dentro], [s_ for s_ in sessoes if s_.nome != fora])
        mod = ModeloKart(veiculo_de_calibracao(cal))
        res = [analisar_volta(v, tr, {"cv": mod}, setores) for v in vs_fora]
        m = avaliar(res, "cv", mod, w)
        linhas.append({
            "sessao_fora": fora, "voltas": len(vs_fora),
            "calibrada_com": sorted({v["sessao"] for v in dentro}),
            "mu_esq_g": cal["mu_esquerda"], "mu_dir_g": cal["mu_direita"], "freio_m_s2": cal["brake_max"],
            "tempo_volta_erro_pct_5_melhores": m["tempo_volta_erro_pct"]["media_5_melhores"],
            "vmin_curvas_erro_medio_kmh": m["vmin_curvas_erro_medio_kmh"],
            "aceleracao_erro_m_s2": m["aceleracao"]["erro_medio_m_s2"],
            "frenagem_erro_pct": m["frenagem_25pct_mais_fortes_m_s2"]["erro_pct"],
        })
        l = linhas[-1]
        print(f"  fora: {fora} ({l['voltas']} voltas) | mu {l['mu_esq_g']:.2f}/{l['mu_dir_g']:.2f} g | "
              f"volta {l['tempo_volta_erro_pct_5_melhores']:+.2f}% | curvas {l['vmin_curvas_erro_medio_kmh']:+.1f} km/h | "
              f"acel {l['aceleracao_erro_m_s2']:+.2f} m/s2 | freio {l['frenagem_erro_pct']:+.1f}%")
    return linhas


def main():
    tr = get_track(DEFAULT_TRACK)
    sessoes, _, validas, setores = recortar_voltas(tr, verbose=False)
    val = [v for v in validas if v["sessao"] not in SESSOES_CALIBRACAO]
    cal = [v for v in validas if v["sessao"] in SESSOES_CALIBRACAO]
    sess_val = sorted({v["sessao"] for v in val})
    modelos = {"novo": ModeloKart(VEHICLES[DEFAULT_VEHICLE]), "anterior": ModeloAnterior()}
    print(f"[validacao] {len(val)} voltas das sessoes {', '.join(sess_val)} (fora da calibracao: "
          f"{', '.join(SESSOES_CALIBRACAO)}, {len(cal)} voltas)")

    res = [analisar_volta(v, tr, modelos, setores) for v in val]
    melhor = min(res, key=lambda r: r["tempo_s"])
    w = int(round(JANELA_SUSTENTADA_S * TAXA_HZ))

    rel = {"sessoes_validacao": sess_val, "sessoes_calibracao": list(SESSOES_CALIBRACAO),
           "voltas_validacao": len(res), "modelos": {}}
    for nome, mod in modelos.items():
        rel["modelos"][nome] = avaliar(res, nome, mod, w)
        imprimir(nome, rel["modelos"][nome])

    print("\n== validacao cruzada (cada sessao fica de fora uma vez) ==")
    rel["validacao_cruzada"] = validacao_cruzada(tr, sessoes, validas, setores, w)

    path = os.path.join(ROOT, "data", "telemetria", "validacao_fisica.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rel, f, indent=1, ensure_ascii=False)
    _figura(tr, melhor, res, rel, modelos)
    print(f"\n[ok] {path}")


def _figura(tr, melhor, res, rel, modelos):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cores = {"novo": "#2563eb", "anterior": "#dc2626"}
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0, :])
    for c in tr.curves:
        ax.axvspan(c["s_inicio"], c["s_fim"], color="#f1f5f9", zorder=0)
        ax.text(0.5 * (c["s_inicio"] + c["s_fim"]), 44, str(c["numero"]), ha="center", fontsize=9, color="#475569")
    ax.plot(melhor["s_u"], melhor["v_med"] * 3.6, color="#16a34a", lw=1.8,
            label=f"medido – melhor volta da sessão de validação ({melhor['tempo_s']:.3f} s)")
    for nome in ("novo", "anterior"):
        p = melhor["pred"][nome]
        ax.plot(melhor["s_u"], p["v"] * 3.6, color=cores[nome], lw=1.3, ls="-" if nome == "novo" else "--",
                label=f"limite do modelo {nome} na mesma trajetória ({p['tempo_s']:.3f} s)")
    ax.set_xlim(0, tr.length)
    ax.set_ylim(40, 125)
    ax.set_xlabel("distância (m)")
    ax.set_ylabel("velocidade (km/h)")
    ax.set_title("Validação na sessão 0517 (fora da calibração): velocidade medida × limite físico do modelo")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[1, 0])
    xs = np.arange(3)
    med = melhor["setores_med"]
    ax.bar(xs - 0.27, med, 0.27, color="#16a34a", label="medido")
    for j, nome in enumerate(("novo", "anterior")):
        ax.bar(xs + 0.27 * j, melhor["pred"][nome]["setores"], 0.27, color=cores[nome], label=f"modelo {nome}")
    ax.set_xticks(xs)
    ax.set_xticklabels(["setor 1", "setor 2", "setor 3"])
    ax.set_ylim(min(med) * 0.85, max(med) * 1.05)
    ax.set_ylabel("tempo (s)")
    ax.set_title("Tempos por setor – melhor volta de validação")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    ax = fig.add_subplot(gs[1, 1])
    for nome in ("novo", "anterior"):
        mm = np.concatenate([r["curvas_vmin_med"] for r in res]) * 3.6
        pp = np.concatenate([r["pred"][nome]["curvas_vmin"] for r in res]) * 3.6
        ax.plot(mm, pp, "o", ms=3, alpha=0.6, color=cores[nome],
                label=f"modelo {nome} (erro médio {rel['modelos'][nome]['vmin_curvas_erro_medio_kmh']:+.1f} km/h)")
    lim = [48, 95]
    ax.plot(lim, lim, color="#64748b", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("medida (km/h)")
    ax.set_ylabel("limite do modelo (km/h)")
    ax.set_title("Velocidade mínima em cada curva (todas as voltas)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[1, 2])
    for nome in ("novo", "anterior"):
        fb = np.array(rel["modelos"][nome]["aceleracao"]["faixas"])
        if nome == "novo":
            ax.plot(fb[:, 0], fb[:, 1], "o", color="#16a34a", ms=5, label="medido (p95 por faixa)")
        ax.plot(fb[:, 0], fb[:, 2], color=cores[nome], ls="-" if nome == "novo" else "--",
                label=f"modelo {nome} (erro {rel['modelos'][nome]['aceleracao']['erro_medio_m_s2']:+.2f} m/s²)")
    fr = {n: rel["modelos"][n]["frenagem_25pct_mais_fortes_m_s2"] for n in modelos}
    ax.set_xlabel("velocidade (km/h)")
    ax.set_ylabel("aceleração a plena carga (m/s²)")
    ax.set_title(f"Aceleração | frenagens fortes: medida {fr['novo']['medida']:.2f}, "
                 f"novo {fr['novo']['modelo']:.2f}, anterior {fr['anterior']['modelo']:.2f} m/s²", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = os.path.join(ROOT, "exports", "validacao_fisica.png")
    fig.savefig(out, dpi=115)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
