"""
Treinamento headless (sem janela) da rede neural no Kartódromo de Cuiabá.

Uso:
    python train.py                                  # PPO 3x64, tracado do piloto, kart calibrado
    python train.py --arch 2x64                      # rede antiga, com 2 camadas ocultas
    python train.py --algo dqn --timesteps 500000    # DQN 3x128 (rede antiga: --arch 2x128)
    python train.py --timesteps 3000000 --envs 10
    python train.py --continuar models/xxx.zip      # continua o treino de um modelo salvo

Treina com varios ambientes em paralelo (processos). Todo episodio comeca na
saida da ultima curva, no inicio da reta principal, e o cronometro so abre
quando o kart cruza a linha (como a volta rapida do piloto, depois da volta de
aquecimento). Ao sair da pista, o episodio acaba e o kart volta para a saida da
ultima curva. A cada --eval-every
passos, roda a politica determinista por ~4 voltas e guarda o modelo que fez a
melhor volta, desde que a avaliacao inteira termine sem sair da pista; esse e o modelo salvo em
models/<algo>_<pista>_<kart>_<arquitetura>_<data>.zip, que o main.py carrega
automaticamente (o mais recente).

Tambem grava a curva de aprendizado (tempo de volta x passos de treino) em
exports/curva_aprendizado_<algo>_<data>.csv e .png.
"""

import argparse
import csv
import os
import time

import numpy as np

from tracks import get_track, DEFAULT_TRACK
from vehicles import DEFAULT_VEHICLE
from rl_runner import make_model, evaluate, best_flying_lap, parse_arch, arch_tag, model_arch


ROOT = os.path.dirname(os.path.abspath(__file__))
EVAL_TIME_S = 150.0   # avaliacao: ~4 voltas lancadas
MODELS_DIR = os.path.join(ROOT, "models")
EXPORTS_DIR = os.path.join(ROOT, "exports")


def _make_env(continuous, seed, penalidade_saida=None):
    def _init():
        from gym_env import KartGymEnv
        from stable_baselines3.common.monitor import Monitor
        env = KartGymEnv(track=get_track(DEFAULT_TRACK), continuous=continuous, seed=seed)
        if penalidade_saida is not None:
            env.env.OFFTRACK_PENALTY = penalidade_saida
        return Monitor(env)
    return _init


def main():
    p = argparse.ArgumentParser(description="Treino headless da rede neural (DQN/PPO)")
    p.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--arch", default=None,
                   help="camadas ocultas. Padrao: 3x64 no PPO e 3x128 no DQN (rede antiga: 2x64 / 2x128)")
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--envs", type=int, default=8, help="ambientes em paralelo (PPO)")
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--gamma", type=float, default=None, help="fator de desconto (padrao do algoritmo: 0,99)")
    p.add_argument("--penalidade-saida", type=float, default=None,
                   help="recompensa ao sair da pista (padrao do ambiente: -100)")
    p.add_argument("--sde", type=int, default=None, metavar="N",
                   help="PPO: reamostra o ruido gSDE a cada N passos (padrao 4); 0 = ruido independente por passo")
    p.add_argument("--continuar", default=None, metavar="MODELO.zip",
                   help="continua o treino de um modelo PPO/DQN salvo (mesma arquitetura)")
    args = p.parse_args()

    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(EXPORTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    layers = parse_arch(args.arch, args.algo)
    tag = arch_tag(layers)
    out = args.out or os.path.join(MODELS_DIR, f"{args.algo}_{DEFAULT_TRACK}_{DEFAULT_VEHICLE}_{tag}_{ts}.zip")
    track = get_track(DEFAULT_TRACK)

    continuous = args.algo == "ppo"
    n_envs = args.envs if args.algo == "ppo" else 1
    fns = [_make_env(continuous, args.seed + i, args.penalidade_saida) for i in range(n_envs)]
    vec = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)

    overrides = {}
    if args.algo == "ppo":
        # mantem ~2048 transicoes por atualizacao, qualquer que seja o n. de envs
        overrides["n_steps"] = max(64, 2048 // n_envs)
    if args.gamma is not None:
        overrides["gamma"] = args.gamma
    if args.sde is not None and args.algo == "ppo":
        if args.sde > 0:
            overrides["sde_sample_freq"] = args.sde
        else:   # ruido gaussiano independente a cada passo (configuracao antiga)
            from rl_runner import PPO_KWARGS
            overrides["use_sde"] = False
            overrides["policy_kwargs"] = dict(PPO_KWARGS["policy_kwargs"], log_std_init=-0.5, ortho_init=True)
    if args.continuar:
        from rl_runner import load_model
        model = load_model(args.algo, args.continuar, env=vec)
        layers = model_arch(model)
        tag = arch_tag(layers)
        print(f"[INFO] continuando o treino de {args.continuar}", flush=True)
    else:
        model = make_model(args.algo, vec, verbose=0, seed=args.seed, arch=layers, **overrides)

    log_rows = []
    state = {"best": None, "t0": time.time(), "train_laps": [],
             "next_eval": model.num_timesteps + args.eval_every}

    class EvalCb(BaseCallback):
        def _on_step(self):
            for info in self.locals.get("infos", []):
                if info.get("lap_time_s") is not None:
                    state["train_laps"].append(info["lap_time_s"])
            if self.num_timesteps >= state["next_eval"]:
                state["next_eval"] += args.eval_every
                env = evaluate(self.model, args.algo, track, max_time_s=EVAL_TIME_S)
                laps = env.episode_laps
                best = best_flying_lap(laps)
                flying = [t for t, f in laps if f]
                train_best = min(state["train_laps"]) if state["train_laps"] else None
                log_rows.append({
                    "timesteps": self.num_timesteps,
                    "minutos": round((time.time() - state["t0"]) / 60, 2),
                    "voltas_avaliacao": len(laps),
                    "melhor_volta_lancada_s": round(best, 3) if best else "",
                    "media_voltas_lancadas_s": round(float(np.mean(flying)), 3) if flying else "",
                    "distancia_m": round(env.progress_m, 1),
                    "saiu_da_pista": env.off_track,
                    "voltas_no_treino": len(state["train_laps"]),
                    "melhor_volta_treino_s": round(train_best, 3) if train_best else "",
                })
                tag = ""
                # so vale como "melhor modelo" se a avaliacao inteira terminou sem
                # sair da pista: uma volta rapida seguida de batida nao e confiavel
                limpa = not env.off_track and not env.stalled
                if best is not None and limpa and (state["best"] is None or best < state["best"]):
                    state["best"] = best
                    self.model.save(out)
                    tag = "  <- melhor, salvo"
                print(f"[{self.num_timesteps:>9,d} passos | {log_rows[-1]['minutos']:6.1f} min] "
                      f"avaliacao: {len(laps)} voltas, melhor lancada "
                      f"{'%.2f s' % best if best else '-':>8}, {env.progress_m:7.0f} m"
                      f"{' (saiu)' if env.off_track else (' (parou)' if env.stalled else '')} | treino: {len(state['train_laps'])} voltas"
                      f"{', melhor %.2f s' % train_best if train_best else ''}{tag}", flush=True)
            return True

    print(f"[INFO] {args.algo.upper()} {tag} {layers} | pista {track.name} ({track.length:.1f} m) | "
          f"{args.timesteps:,d} passos | {n_envs} env(s) | largada na saida da ultima curva", flush=True)
    model.learn(total_timesteps=args.timesteps, callback=EvalCb(), progress_bar=False,
                reset_num_timesteps=not args.continuar)
    vec.close()

    if state["best"] is None:
        model.save(out)
        print(f"[AVISO] Nenhuma volta completa na avaliacao; salvei o ultimo modelo: {out}")
    else:
        print(f"[OK] Melhor volta lancada da IA: {state['best']:.2f} s -> {out}")

    nome = os.path.splitext(os.path.basename(out))[0]
    base = os.path.join(EXPORTS_DIR, f"curva_aprendizado_{nome}")
    if log_rows:
        with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
            w.writeheader()
            w.writerows(log_rows)
        _plot_curve(log_rows, base + ".png", f"{args.algo.upper()} {tag}", track.name)
        print(f"[OK] Curva de aprendizado: {base}.csv / .png")


def _plot_curve(rows, path, algo, track_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [r["timesteps"] for r in rows if r["melhor_volta_lancada_s"] != ""]
    ys = [r["melhor_volta_lancada_s"] for r in rows if r["melhor_volta_lancada_s"] != ""]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if xs:
        ax.plot(xs, ys, marker="o", ms=3, color="#2563eb", label=f"IA ({algo}) - politica determinista")
        best = np.minimum.accumulate(ys)
        ax.plot(xs, best, color="#dc2626", lw=1.5, label="melhor ate o momento")
        ax.legend()
    ax.set_xlabel("Passos de treino")
    ax.set_ylabel("Melhor volta lançada (s)")
    ax.set_title(f"Curva de aprendizado - {track_name}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
