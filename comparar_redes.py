"""
Experimento: a rede PPO melhora com uma camada oculta a mais?

Treina as arquiteturas indicadas (padrao: 2x64, a rede original, e 3x64, com
uma camada a mais) com varias sementes, em paralelo, nas mesmas condicoes
(pista, kart, passos, hiperparametros). Depois compara a melhor volta lancada
de cada execucao (politica determinista largando do grid) e a curva de
aprendizado media, e grava:
    exports/comparacao_redes.csv
    exports/comparacao_redes.png
    models/comparacao/<arquitetura>_s<semente>.zip

Uso:
    python comparar_redes.py                               # 2x64 x 3x64, 3 sementes, 4M passos
    python comparar_redes.py --archs 2x64 3x64 3x128 --seeds 0 1 --timesteps 2000000
    python comparar_redes.py --so-relatorio                # refaz so a tabela e o grafico
"""

import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np

from piloto import carregar_referencia
from tracks import DEFAULT_TRACK

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_MODELS = os.path.join(ROOT, "models", "comparacao")
EXPORTS = os.path.join(ROOT, "exports")


def _curva(arch, seed):
    path = os.path.join(EXPORTS, f"curva_aprendizado_{arch}_s{seed}.csv")
    if not os.path.exists(path):
        return None
    xs, ys = [], []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            xs.append(int(r["timesteps"]))
            ys.append(float(r["melhor_volta_lancada_s"]) if r["melhor_volta_lancada_s"] else np.nan)
    return np.array(xs), np.array(ys)


def relatorio(archs, seeds, saida="comparacao_redes",
              titulo="2 camadas ocultas x 3 camadas ocultas – traçado do piloto, kart calibrado"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pilot = carregar_referencia(DEFAULT_TRACK)
    linhas = []
    fig, ax = plt.subplots(figsize=(9, 5))
    cores = ["#64748b", "#2563eb", "#16a34a", "#dc2626", "#9333ea"]
    for ci, arch in enumerate(archs):
        curvas = []
        for sd in seeds:
            c = _curva(arch, sd)
            if c is None:
                continue
            xs, ys = c
            best_ate = np.fmin.accumulate(ys)
            curvas.append((xs, best_ate))
            ok = np.isfinite(ys)
            linhas.append({
                "arquitetura": arch, "semente": sd,
                "melhor_volta_s": round(float(np.nanmin(ys)), 3) if ok.any() else "",
                "passos_ate_1a_volta": int(xs[ok][0]) if ok.any() else "",
                "passos_ate_melhor": int(xs[int(np.nanargmin(ys))]) if ok.any() else "",
            })
            ax.plot(xs, best_ate, color=cores[ci % len(cores)], lw=0.8, alpha=0.35)
        if curvas:
            n = min(len(x) for x, _ in curvas)
            pilha = np.stack([y[:n] for _, y in curvas])
            media = np.full(n, np.nan)
            com_volta = np.isfinite(pilha).any(axis=0)
            media[com_volta] = np.nanmean(pilha[:, com_volta], axis=0)
            ax.plot(curvas[0][0][:n], media, color=cores[ci % len(cores)], lw=2.2,
                    label=f"PPO {arch} (média de {len(curvas)} sementes)")
    if pilot:
        ax.axhline(pilot["lap_s"], color="#ea580c", ls="--", lw=1.5,
                   label=f"piloto {pilot['name']}: {pilot['lap_s']:.3f} s")
    ax.set_xlabel("passos de treino")
    ax.set_ylabel("melhor volta lançada até o momento (s)")
    ax.set_title(titulo)
    vals = [r["melhor_volta_s"] for r in linhas if r["melhor_volta_s"] != ""]
    if vals:
        ax.set_ylim(min(vals + ([pilot["lap_s"]] if pilot else [])) - 0.5, max(vals) + 4)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(EXPORTS, f"{saida}.png"), dpi=130)
    with open(os.path.join(EXPORTS, f"{saida}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arquitetura", "semente", "melhor_volta_s", "passos_ate_1a_volta",
                                          "passos_ate_melhor"])
        w.writeheader()
        w.writerows(linhas)
    print("\nResultado (melhor volta lançada de cada execução):")
    for arch in archs:
        v = [r["melhor_volta_s"] for r in linhas if r["arquitetura"] == arch and r["melhor_volta_s"] != ""]
        if v:
            print(f"  PPO {arch}: média {np.mean(v):.3f} s | melhor {min(v):.3f} s | pior {max(v):.3f} s "
                  f"| sementes {[round(x, 3) for x in v]}")
    if pilot:
        print(f"  Piloto {pilot['name']}: {pilot['lap_s']:.3f} s (média das 5 melhores {pilot['media5_s']:.3f} s)")
    print(f"[ok] {os.path.join(EXPORTS, saida + '.png')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archs", nargs="+", default=["2x64", "3x64"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--timesteps", type=int, default=4_000_000)
    p.add_argument("--envs", type=int, default=3)
    p.add_argument("--so-relatorio", action="store_true")
    p.add_argument("--saida", default="comparacao_redes", help="nome dos arquivos em exports/")
    p.add_argument("--titulo", default="2 camadas ocultas x 3 camadas ocultas – traçado do piloto, kart calibrado")
    args = p.parse_args()
    if not args.so_relatorio:
        os.makedirs(OUT_MODELS, exist_ok=True)
        procs = []
        t0 = time.time()
        for arch in args.archs:
            for sd in args.seeds:
                out = os.path.join(OUT_MODELS, f"{arch}_s{sd}.zip")
                log = open(os.path.join(OUT_MODELS, f"{arch}_s{sd}.log"), "w")
                cmd = [sys.executable, os.path.join(ROOT, "train.py"), "--arch", arch, "--seed", str(sd),
                       "--timesteps", str(args.timesteps), "--envs", str(args.envs), "--out", out]
                procs.append((arch, sd, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log))
                print(f"[iniciado] {arch} semente {sd}", flush=True)
        for arch, sd, pr, log in procs:
            pr.wait()
            log.close()
            print(f"[fim] {arch} semente {sd} (codigo {pr.returncode}) - {(time.time() - t0) / 60:.1f} min",
                  flush=True)
    relatorio(args.archs, args.seeds, args.saida, args.titulo)


if __name__ == "__main__":
    main()
