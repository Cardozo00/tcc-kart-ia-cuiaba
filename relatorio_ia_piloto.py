"""
Relatorio da melhor volta da IA contra a melhor volta do piloto real.

Roda a politica de forma determinista (largada na saida da ultima curva, ~4 voltas),
pega a melhor volta lancada e compara com a melhor volta do MyChron:
tempo total, tempo por setor, velocidade x distancia, delta de tempo ao longo
da volta e as duas trajetorias no mapa.

Saidas: exports/ia_vs_piloto.png e exports/ia_vs_piloto.json

Uso:
    python relatorio_ia_piloto.py                       # ultimo modelo PPO do tracado do piloto
    python relatorio_ia_piloto.py --load models/xxx.zip
"""

import argparse
import glob
import json
import os

import numpy as np

from environment import DT
from piloto import carregar_referencia
from rl_runner import load_model, evaluate
from tracks import get_track, DEFAULT_TRACK
from vehicles import DEFAULT_VEHICLE

ROOT = os.path.dirname(os.path.abspath(__file__))


def ultimo_modelo(track, vehicle):
    fs = glob.glob(os.path.join(ROOT, "models", f"ppo_{track}_{vehicle}_*.zip"))
    return max(fs, key=os.path.getmtime) if fs else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--load", default=None)
    p.add_argument("--track", default=DEFAULT_TRACK)
    p.add_argument("--vehicle", default=DEFAULT_VEHICLE)
    args = p.parse_args()
    path = args.load or ultimo_modelo(args.track, args.vehicle)
    if not path:
        raise SystemExit("Nenhum modelo PPO encontrado. Rode train.py primeiro.")
    tr = get_track(args.track)
    pilot = carregar_referencia(args.track)
    model = load_model("ppo", path)
    env = evaluate(model, "ppo", tr, args.vehicle, max_time_s=180.0)
    if env.best_lap_trace is None:
        raise SystemExit("A IA nao completou nenhuma volta na avaliacao.")
    lancadas = [t for t, f in env.episode_laps if f]
    trace = np.array(env.best_lap_trace)        # (s, x, y, v) a cada passo de 0,05 s
    s_ia = np.maximum.accumulate(trace[:, 0])
    t_ia = (np.arange(len(trace)) + 1) * DT
    t_ia *= env.best_lap_s / t_ia[-1]           # ajusta ao tempo interpolado na linha
    v_ia = trace[:, 3]

    out = {"modelo": os.path.basename(path), "voltas_avaliacao": [round(t, 3) for t, _ in env.episode_laps],
           "melhor_volta_ia_s": round(env.best_lap_s, 3)}
    if pilot:
        lims = pilot["setores_m"]
        set_ia = [float(np.interp(b, s_ia, t_ia) - np.interp(a, s_ia, t_ia)) if a > 0 else
                  float(np.interp(b, s_ia, t_ia)) for a, b in zip(lims[:-1], lims[1:])]
        set_pi = [float(np.interp(b, pilot["s"], pilot["t"]) - np.interp(a, pilot["s"], pilot["t"])) if a > 0 else
                  float(np.interp(b, pilot["s"], pilot["t"])) for a, b in zip(lims[:-1], lims[1:])]
        out.update({
            "melhor_volta_piloto_s": pilot["lap_s"],
            "diferenca_s": round(env.best_lap_s - pilot["lap_s"], 3),
            "diferenca_pct": round(100 * (env.best_lap_s - pilot["lap_s"]) / pilot["lap_s"], 2),
            "setores_m": lims,
            "setores_ia_s": [round(x, 3) for x in set_ia],
            "setores_piloto_s": [round(x, 3) for x in set_pi],
            "vmax_ia_kmh": round(float(v_ia.max() * 3.6), 1),
            "vmin_ia_kmh": round(float(v_ia.min() * 3.6), 1),
            "vmax_piloto_kmh": round(float(np.max([q[3] for q in pilot["trace"]]) * 3.6), 1),
            "vmin_piloto_kmh": round(float(np.min([q[3] for q in pilot["trace"]]) * 3.6), 1),
        })
    with open(os.path.join(ROOT, "exports", "ia_vs_piloto.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    _figura(tr, pilot, s_ia, t_ia, v_ia, trace, env.best_lap_s, out)


def _figura(tr, pilot, s_ia, t_ia, v_ia, trace, lap_ia, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(17, 8.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], height_ratios=[1.6, 1])
    ax = fig.add_subplot(gs[0, 0])
    for c in tr.curves:
        ax.axvspan(c["s_inicio"], c["s_fim"], color="#f1f5f9", zorder=0)
        ax.text(0.5 * (c["s_inicio"] + c["s_fim"]), 43, str(c["numero"]), ha="center", fontsize=9, color="#475569")
    if pilot:
        ax.plot(pilot["s"], np.array([q[3] for q in pilot["trace"]]) * 3.6, color="#16a34a", lw=1.6,
                label=f"piloto {pilot['name']} ({pilot['lap_s']:.3f} s)")
    ax.plot(s_ia, v_ia * 3.6, color="#9333ea", lw=1.6, label=f"IA PPO ({lap_ia:.3f} s)")
    ax.set_xlim(0, tr.length)
    ax.set_ylim(40, 112)
    ax.set_ylabel("velocidade (km/h)")
    ax.set_title("Melhor volta: IA × piloto real (curvas sombreadas)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax)
    if pilot:
        ss = np.linspace(1, min(s_ia[-1], pilot["s"][-1]) - 1, 600)
        delta = np.interp(ss, s_ia, t_ia) - np.interp(ss, pilot["s"], pilot["t"])
        ax2.fill_between(ss, delta, 0, where=delta < 0, color="#16a34a", alpha=0.3, label="IA à frente")
        ax2.fill_between(ss, delta, 0, where=delta >= 0, color="#dc2626", alpha=0.3, label="IA atrás")
        ax2.plot(ss, delta, color="#0f172a", lw=1)
        for b in pilot["setores_m"][1:-1]:
            ax2.axvline(b, color="#94a3b8", ls="--", lw=0.8)
        ax2.legend(loc="lower left", fontsize=8)
    ax2.axhline(0, color="#64748b", lw=0.8)
    ax2.set_xlabel("distância desde a linha de chegada (m)")
    ax2.set_ylabel("delta de tempo IA − piloto (s)")
    ax2.grid(alpha=0.25)
    ax3 = fig.add_subplot(gs[:, 1])
    le, re = tr.left_edge, tr.right_edge
    ax3.fill(np.r_[le[:, 0], re[::-1, 0]], np.r_[le[:, 1], re[::-1, 1]], color="#e2e8f0")
    ax3.plot(*np.vstack([le, le[:1]]).T, color="#475569", lw=0.8)
    ax3.plot(*np.vstack([re, re[:1]]).T, color="#475569", lw=0.8)
    if pilot:
        ax3.plot(pilot["x"], pilot["y"], color="#16a34a", lw=1.2, label="piloto")
    ax3.plot(trace[:, 1], trace[:, 2], color="#9333ea", lw=1.2, label="IA")
    for c in tr.curves:
        i = int(np.searchsorted(tr.s, 0.5 * (c["s_inicio"] + c["s_fim"]))) % tr.n
        side = -1 if c["sentido"] == "esquerda" else 1
        q = tr.pts[i] + tr.normal[i] * side * (tr.half_w[i] + 7)
        ax3.text(q[0], q[1], str(c["numero"]), ha="center", va="center", fontsize=9,
                 bbox=dict(boxstyle="circle", fc="white", ec="#475569", lw=0.6))
    ax3.set_aspect("equal")
    ax3.legend(loc="lower right")
    ax3.set_title("Trajetórias")
    ax3.axis("off")
    if pilot:
        txt = (f"IA {lap_ia:.3f} s × piloto {pilot['lap_s']:.3f} s  ({out['diferenca_s']:+.3f} s)\n"
               + "  ".join(f"S{j + 1}: {a:.2f} × {b:.2f}" for j, (a, b) in
                           enumerate(zip(out["setores_ia_s"], out["setores_piloto_s"]))))
        fig.suptitle(txt, fontsize=12)
    fig.tight_layout()
    path = os.path.join(ROOT, "exports", "ia_vs_piloto.png")
    fig.savefig(path, dpi=120)
    print(f"[ok] {path}")


if __name__ == "__main__":
    main()
