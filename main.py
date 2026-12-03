"""
Prototipo TCC - loop principal.

main() roda em loop: a cada iteracao pergunta o algoritmo (PPO ou DQN) e
entra na sessao de treinamento/execucao no tracado do piloto, com o kart
calibrado. Ao clicar "Reconfigurar", a sessao retorna "back" e o loop volta
a escolha do algoritmo sem encerrar o app.
"""

import argparse
import os
import sys
import time
import pygame

from tracks import get_track, DEFAULT_TRACK
from vehicles import DEFAULT_VEHICLE
from piloto import carregar_referencia
from environment import KartEnv
from metrics import MetricsTracker
from renderer import Renderer, fmt_lap, show_algo_picker, draw_nn_panel


MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
EXPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EXPORTS_DIR, exist_ok=True)


# --- Controle de velocidade da simulacao -------------------------------------
SPEED_LEVELS = [0.25, 0.5, 1.0, 2.0, 4.0, 16.0]
DEFAULT_SPEED_IDX = 2   # 1x = tempo real (20 passos de 0,05 s por segundo)


def speed_to_step_delay(mult):
    """Delay (s) por env.step() durante o treino no thread do SB3.
    Em 1x o kart anda em tempo real; em 16x, sem delay (vazao maxima)."""
    if mult >= 16.0:
        return 0.0
    return 0.05 / mult


def speed_to_steps_per_frame(mult, fps):
    """Quantos env.step por frame no modo execucao (1x = tempo real)."""
    return max(1, int(round(20.0 * mult / fps)))


def _latest_model(prefix, suffix):
    files = [f for f in os.listdir(MODELS_DIR) if f.startswith(prefix) and f.endswith(suffix)]
    if not files:
        return None
    files.sort(key=lambda f: os.path.getmtime(os.path.join(MODELS_DIR, f)), reverse=True)
    return os.path.join(MODELS_DIR, files[0])


def _algo_from_path(path, default):
    name = os.path.basename(path)
    for a in ("ppo", "dqn"):
        if name.startswith(a + "_"):
            return a
    return default


def parse_args():
    p = argparse.ArgumentParser(description="Prototipo TCC - IA de kart no Kartodromo de Cuiaba")
    p.add_argument("--algo", choices=["dqn", "ppo"], default=None)
    p.add_argument("--load", default=None, help="modelo .zip (DQN/PPO)")
    p.add_argument("--no-train", action="store_true", help="so executa o modelo (sem treinar)")
    p.add_argument("--train-new", action="store_true", help="ignora modelos salvos e treina do zero")
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--arch", default=None,
                   help="camadas ocultas ao treinar no app. Padrao: 3x64 (PPO) e 3x128 (DQN)")
    p.add_argument("--timesteps", type=int, default=None, help="passos de treino no app (DQN/PPO)")
    p.add_argument("--tempo-piloto", type=float, default=None,
                   help="sobrescreve a melhor volta do piloto (s); por padrao vem da telemetria importada")
    return p.parse_args()


def main():
    args = parse_args()
    first = True

    while True:
        track_key, vehicle_key = DEFAULT_TRACK, DEFAULT_VEHICLE
        load_path = args.load if first else None
        algo = (args.algo if first else None) or (_algo_from_path(load_path, None) if load_path else None)
        algo = algo or show_algo_picker()
        if not algo:
            break

        track = get_track(track_key)
        env = KartEnv(track, vehicle_key=vehicle_key, seed=42)
        pilot = carregar_referencia(track_key)
        if args.tempo_piloto:
            pilot = dict(pilot or {"name": "Piloto"}, lap_s=args.tempo_piloto)
        if pilot:
            print(f"[INFO] Referência do piloto {pilot['name']}: melhor volta {pilot['lap_s']:.3f} s")

        result = run_rl(args, env, track, track_key, vehicle_key, algo, load_path, pilot)

        first = False
        if result == "quit":
            break

    pygame.quit()
    return 0


# ----------------------------------------------------------------- common ---
def _flash_factory():
    state = {"msg": "", "until": 0.0}

    def flash(text, secs=3.0):
        state["msg"] = text
        state["until"] = time.time() + secs
        print("[OK] " + text)

    def get():
        if state["msg"] and time.time() < state["until"]:
            return state["msg"]
        return ""

    return flash, get


def _hud_lines(algo_label, env, episode, speed_mult, metrics, flash_msg):
    if env.lap_timing:
        volta = f"Volta atual: {fmt_lap(env.lap_time_s)}   ({100.0 * env.lap_dist / env.track.length:3.0f}% da volta)"
    else:
        volta = "Volta atual: aquecimento (o cronômetro abre na linha)"
    lines = [
        f"{algo_label}   |   simulação {speed_mult:g}x",
        f"Episódio {episode}   Tempo {env.time_s:5.1f} s",
        f"Velocidade: {env.speed * 3.6:5.1f} km/h   Grip: {env.grip_use * 100:3.0f}%",
        volta,
        f"Última volta: {fmt_lap(env.last_lap_s)}   Voltas: {env.completed_laps}",
        metrics.summary(),
    ]
    if flash_msg:
        lines.append("> " + flash_msg)
    return lines


class _Speed:
    def __init__(self, renderer, flash):
        self.idx = DEFAULT_SPEED_IDX
        self.renderer = renderer
        self.flash = flash
        renderer.set_speed_label(self.mult)

    @property
    def mult(self):
        return SPEED_LEVELS[self.idx]

    def cycle(self, delta=1):
        self.idx = (self.idx + delta) % len(SPEED_LEVELS)
        self.renderer.set_speed_label(self.mult)
        self.flash(f"Velocidade: {self.mult:g}x", 2.0)


def _is_plus(key):
    return key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS)


def _is_minus(key):
    return key in (pygame.K_MINUS, pygame.K_UNDERSCORE, pygame.K_KP_MINUS)


# ------------------------------------------------------------- DQN / PPO ---
def run_rl(args, env, track, track_key, vehicle_key, algo, load_path=None, pilot=None):
    try:
        from gym_env import KartGymEnv
        from rl_runner import RLRunner
    except ImportError as e:
        print("[ERRO] Dependencias das redes neurais faltando:", e)
        print("       Execute: pip install stable-baselines3 gymnasium")
        return "back"

    gym_env = KartGymEnv(base_env=env, continuous=(algo == "ppo"))
    label = "PPO (rede neural)" if algo == "ppo" else "DQN (rede neural)"

    runner = None
    if load_path:
        runner = RLRunner.load(load_path, gym_env, algo)
        print(f"[OK] {algo.upper()} carregado: {load_path}")
    elif not args.train_new:
        latest = _latest_model(f"{algo}_{track_key}_{vehicle_key}_", ".zip")
        if latest:
            runner = RLRunner.load(latest, gym_env, algo)
            print(f"[INFO] {algo.upper()} carregado: {os.path.basename(latest)}")
    if runner is None:
        if args.no_train:
            print(f"[ERRO] Nenhum modelo {algo.upper()} salvo para executar. Rode: python train.py --algo {algo}")
            return "back"
        runner = RLRunner(gym_env, algo=algo, total_timesteps=args.timesteps, arch=args.arch)

    metrics = MetricsTracker(reference_lap_s=pilot and pilot["lap_s"])
    renderer = Renderer(env, title=f"TCC - {algo.upper()} - {track.name}", pilot=pilot)
    flash, flash_get = _flash_factory()
    speed = _Speed(renderer, flash)

    episode_state = {"count": 0}

    def on_episode_end(ep_rew, ep_steps, info):
        episode_state["count"] += 1
        laps = info.get("episode_laps", [])
        metrics.log_episode(episode_state["count"], ep_rew, ep_steps, len(laps), laps)
        best = min((t for t, _ in laps), default=None)
        print(f"[{algo.upper()} EP {episode_state['count']:4d}] reward={ep_rew:+8.1f} steps={ep_steps:5d} "
              f"laps={len(laps)} best={fmt_lap(best)} ts={runner.timesteps_done}")

    if not runner.play_mode:
        runner.start_training(on_episode_end=on_episode_end)

    obs = env.reset()
    ep_reward = 0.0
    ep_steps = 0
    was_playing = runner.play_mode

    def status_label():
        if runner.training:
            return f"TREINANDO {algo.upper()}"
        return "EXECUTANDO" if runner.play_mode else ""

    def trigger_save():
        if not runner.model:
            flash("Aguarde o inicio do treinamento.")
            return
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(MODELS_DIR, f"{algo}_{track_key}_{vehicle_key}_{ts}.zip")
        runner.save(path)
        flash(f"Modelo salvo: {os.path.basename(path)}")

    def trigger_export():
        paths = metrics.export_plots(EXPORTS_DIR)
        flash(f"Graficos exportados: {len(paths)} PNG em /exports" if paths else "Sem dados para exportar ainda.", 4.0)

    def cleanup():
        runner.stop()
        if runner.thread is not None:
            runner.thread.join(timeout=2.0)

    def restart_play():
        nonlocal obs, ep_reward, ep_steps
        obs = env.reset()
        ep_reward = 0.0
        ep_steps = 0

    while True:
        for ev in renderer.poll_events():
            if ev.type == pygame.QUIT:
                cleanup()
                return "quit"
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    cleanup()
                    return "quit"
                elif ev.key == pygame.K_s:
                    trigger_save()
                elif ev.key == pygame.K_e:
                    trigger_export()
                elif ev.key == pygame.K_r and runner.play_mode:
                    restart_play()
                elif ev.key == pygame.K_b:
                    cleanup()
                    return "back"
                elif _is_plus(ev.key):
                    speed.cycle(+1)
                elif _is_minus(ev.key):
                    speed.cycle(-1)
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                for b in renderer.get_buttons():
                    r = b.handle(ev.pos)
                    if r == "stop" and runner.play_mode:
                        restart_play()
                    elif r == "save":
                        trigger_save()
                    elif r == "export":
                        trigger_export()
                    elif r == "back":
                        cleanup()
                        return "back"
                    elif r == "quit":
                        cleanup()
                        return "quit"
                    elif r == "speed":
                        speed.cycle(+1)

        if runner.training:
            env.step_delay = speed_to_step_delay(speed.mult)
        else:
            env.step_delay = 0.0

        if runner.play_mode:
            if not was_playing:
                # treino acabou: passa a executar a politica largando do grid
                was_playing = True
                restart_play()
                flash("Treino concluido. Executando a politica final a partir do grid.", 5.0)
            spf = speed_to_steps_per_frame(speed.mult, args.fps)
            for _ in range(spf):
                a = runner.predict(obs)
                obs, r, done, info = env.step(a)
                ep_reward += r
                ep_steps += 1
                if done:
                    on_episode_end(ep_reward, ep_steps, info)
                    restart_play()
                    break

        info_lines = _hud_lines(label, env, episode_state["count"] + 1, speed.mult, metrics, flash_get())
        if runner.training:
            info_lines.insert(1, f"Passos de treino: {runner.timesteps_done:,d} / {runner.total_timesteps:,d}".replace(",", "."))

        try:
            activs = runner.compute_activations(gym_env._to_box(env._observe()))
        except Exception:
            activs = None

        def side_panel(surf, rect, font, fsmall, ftiny, fbig):
            draw_nn_panel(
                surf, rect, font, fsmall, ftiny, fbig,
                algo=algo, activations=activs, training=runner.training,
                timesteps=(runner.timesteps_done, runner.total_timesteps),
                arch=runner.arch,
            )

        renderer.draw_frame(info_lines, status_label(), pygame.mouse.get_pos(), side_panel=side_panel)
        renderer.tick(args.fps)


if __name__ == "__main__":
    sys.exit(main())
