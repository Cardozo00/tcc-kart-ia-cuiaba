"""
Treinador / executor das redes neurais (DQN e PPO) via Stable-Baselines3.

`start_training()` dispara um thread que chama `model.learn(...)`. Enquanto
isso, o loop do pygame continua desenhando o mesmo `env` que o SB3 esta
manipulando, e o usuario ve o kart treinando em tempo real.

Terminado o treino, `play_mode = True` e o loop principal passa a usar
`predict(obs)` para executar a politica final (determinista), largando do grid.

- DQN: acoes discretas (21), rede Q com 3 camadas ocultas [128, 128, 128]
  (antes eram 2: [128, 128]).
- PPO: acoes continuas (esterco e acelerador), ator-critico. E o algoritmo
  recomendado para bater o tempo do piloto. Arquitetura padrao: 3 camadas
  ocultas de 64 neuronios [64, 64, 64] (antes eram 2: [64, 64]).
A arquitetura de qualquer um dos dois pode ser trocada por `arch` (ver
NET_ARCHS), por exemplo train.py --arch 2x128.
"""

import threading

import numpy as np


ALGOS = ("dqn", "ppo")

# arquiteturas da rede (camadas ocultas do ator e do critico)
NET_ARCHS = {
    "2x64": [64, 64],          # rede original do prototipo
    "3x64": [64, 64, 64],      # uma camada oculta a mais (padrao)
    "2x128": [128, 128],
    "3x128": [128, 128, 128],
}
# padrao de cada algoritmo: as duas redes neurais tem 3 camadas ocultas
DEFAULT_ARCHS = {"ppo": "3x64", "dqn": "3x128"}
DEFAULT_ARCH = DEFAULT_ARCHS["ppo"]


def parse_arch(arch, algo="ppo"):
    """'3x64' -> [64, 64, 64]; '64,64,32' -> [64, 64, 32]; lista -> lista;
    None -> padrao do algoritmo."""
    if arch is None:
        return list(NET_ARCHS[DEFAULT_ARCHS[algo]])
    if isinstance(arch, (list, tuple)):
        return [int(x) for x in arch]
    if arch in NET_ARCHS:
        return list(NET_ARCHS[arch])
    if "," in arch:
        return [int(x) for x in arch.split(",") if x.strip()]
    n_layers, width = arch.lower().split("x")
    return [int(width)] * int(n_layers)


def model_arch(model):
    """Camadas ocultas de um modelo SB3 ja criado/carregado (PPO ou DQN)."""
    na = getattr(model.policy, "net_arch", None)
    if isinstance(na, dict):
        na = na.get("pi", [])
    if na is None:   # versoes antigas do DQN guardam no q_net
        na = getattr(model.policy.q_net, "net_arch", [])
    return [int(x) for x in na]


def arch_tag(layers):
    layers = list(layers)
    if len(set(layers)) == 1:
        return f"{len(layers)}x{layers[0]}"
    return "-".join(str(x) for x in layers)

DQN_KWARGS = dict(
    learning_rate=5e-4,
    buffer_size=200_000,
    learning_starts=5_000,
    batch_size=128,
    tau=1.0,
    gamma=0.99,
    target_update_interval=2_000,
    train_freq=4,
    gradient_steps=1,
    exploration_fraction=0.25,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.03,
    policy_kwargs={"net_arch": NET_ARCHS[DEFAULT_ARCHS["dqn"]]},
)

PPO_KWARGS = dict(
    n_steps=2048,
    batch_size=256,
    n_epochs=10,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    # exploracao gSDE: o ruido e uma funcao do estado mantida por 4 passos
    # (0,2 s), entao a rede consegue experimentar acoes sustentadas, como
    # acelerar tudo na reta e frear forte depois. Com ruido independente a
    # cada 0,05 s ela ficava presa numa "velocidade de cruzeiro" (ver README).
    use_sde=True,
    sde_sample_freq=4,
    policy_kwargs={"net_arch": NET_ARCHS[DEFAULT_ARCH], "log_std_init": -2.0, "ortho_init": False},
)


def make_model(algo, env, verbose=0, seed=None, arch=None, **overrides):
    from stable_baselines3 import DQN, PPO
    if algo == "dqn":
        kw = dict(DQN_KWARGS, **overrides)
        kw["policy_kwargs"] = dict(kw["policy_kwargs"], net_arch=parse_arch(arch, "dqn"))
        return DQN("MlpPolicy", env, verbose=verbose, seed=seed, **kw)
    if algo == "ppo":
        kw = dict(PPO_KWARGS, **overrides)
        kw["policy_kwargs"] = dict(kw["policy_kwargs"], net_arch=parse_arch(arch, "ppo"))
        return PPO("MlpPolicy", env, verbose=verbose, seed=seed, **kw)
    raise ValueError(f"Algoritmo desconhecido: {algo}")


def load_model(algo, path, env=None):
    from stable_baselines3 import DQN, PPO
    cls = DQN if algo == "dqn" else PPO
    return cls.load(path, env=env)


def evaluate(model, algo, track, vehicle_key=None, max_time_s=None):
    """Roda a politica de forma determinista (largada na saida da ultima
    curva; o cronometro abre na linha, como no piloto) e devolve o KartEnv ao final (voltas em env.episode_laps, tracado
    da melhor volta em env.best_lap_trace)."""
    from environment import KartEnv
    from vehicles import DEFAULT_VEHICLE
    env = KartEnv(track, vehicle_key=vehicle_key or DEFAULT_VEHICLE, max_time_s=max_time_s)
    obs = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs["vec"], deterministic=True)
        action = int(action) if algo == "dqn" else np.asarray(action, dtype=np.float64)
        obs, _, done, _ = env.step(action)
    return env


def best_flying_lap(laps):
    """Melhor volta lancada de uma lista [(tempo_s, lancada)], ou None."""
    flying = [t for t, f in laps if f]
    return min(flying) if flying else None


class RLRunner:
    DEFAULT_TIMESTEPS = {"dqn": 300_000, "ppo": 1_000_000}

    def __init__(self, gym_env, algo="ppo", total_timesteps=None, arch=None):
        if algo not in ALGOS:
            raise ValueError(f"Algoritmo desconhecido: {algo}")
        try:
            import stable_baselines3  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "Stable-Baselines3 nao esta instalado. Execute:\n"
                "  pip install stable-baselines3 gymnasium"
            ) from e
        self.gym_env = gym_env
        self.algo = algo
        self.arch = parse_arch(arch, algo)
        self.total_timesteps = total_timesteps or self.DEFAULT_TIMESTEPS[algo]
        self.timesteps_done = 0
        self.training = False
        self.training_done = False
        self.play_mode = False
        self.model = None
        self.thread = None
        self.episode_callback = None
        self._stop_flag = threading.Event()

    # -- API ------------------------------------------------------------------
    def start_training(self, on_episode_end=None):
        if self.training:
            return
        self.episode_callback = on_episode_end
        self.training = True
        self.thread = threading.Thread(target=self._train, daemon=True, name="RLTrainer")
        self.thread.start()

    def stop(self):
        self._stop_flag.set()

    def predict(self, obs_dict):
        if self.model is None:
            return np.array([0.0, 1.0]) if self.algo == "ppo" else 10
        vec = self.gym_env._to_box(obs_dict)
        action, _ = self.model.predict(vec, deterministic=True)
        if self.algo == "dqn":
            return int(action)
        return np.asarray(action, dtype=np.float64)

    def save(self, path):
        if self.model is None:
            return False
        self.model.save(path)
        return True

    def compute_activations(self, obs_vec):
        """Forward pass camada a camada, para desenhar a rede ao vivo.
        Retorna {input, hidden: [camada 1, camada 2, ...], output} ou None."""
        if self.model is None:
            return None
        try:
            import torch
            if self.algo == "dqn":
                layers = list(self.model.policy.q_net.q_net)
            else:
                layers = list(self.model.policy.mlp_extractor.policy_net) + [self.model.policy.action_net]
            with torch.no_grad():
                x = torch.as_tensor(obs_vec, dtype=torch.float32).unsqueeze(0)
                outs = []
                for layer in layers:
                    x = layer(x)
                    outs.append(x.squeeze(0).cpu().numpy())
            # [Linear, Act, Linear, Act, ..., Linear]: as ocultas sao as saidas
            # de cada funcao de ativacao
            hidden = [o for layer, o in zip(layers, outs) if not isinstance(layer, torch.nn.Linear)]
            return {
                "input": np.asarray(obs_vec).flatten(),
                "hidden": hidden,
                "output": outs[-1],
            }
        except Exception:
            return None

    @classmethod
    def load(cls, path, gym_env, algo):
        runner = cls(gym_env, algo=algo, total_timesteps=1)
        runner.total_timesteps = 0
        runner.model = load_model(algo, path, env=gym_env)
        runner.arch = model_arch(runner.model)
        runner.play_mode = True
        runner.training_done = True
        return runner

    # -- treinamento ----------------------------------------------------------
    def _train(self):
        from stable_baselines3.common.callbacks import BaseCallback
        runner = self

        class StepCb(BaseCallback):
            def __init__(self):
                super().__init__()
                self.ep_rew = 0.0
                self.ep_steps = 0

            def _on_step(self):
                runner.timesteps_done = self.num_timesteps
                rewards = self.locals.get("rewards")
                dones = self.locals.get("dones")
                infos = self.locals.get("infos")
                if rewards is not None and len(rewards) > 0:
                    self.ep_rew += float(rewards[0])
                    self.ep_steps += 1
                if dones is not None and len(dones) > 0 and dones[0]:
                    info = infos[0] if infos else {}
                    if runner.episode_callback:
                        try:
                            runner.episode_callback(self.ep_rew, self.ep_steps, info)
                        except Exception:
                            pass
                    self.ep_rew = 0.0
                    self.ep_steps = 0
                return not runner._stop_flag.is_set()

        try:
            self.model = make_model(self.algo, self.gym_env, arch=self.arch)
            self.model.learn(total_timesteps=self.total_timesteps, callback=StepCb(), progress_bar=False)
        except Exception as e:
            print(f"[ERRO] Falha no treinamento {self.algo.upper()}: {e}")
        finally:
            self.training = False
            self.training_done = True
            self.play_mode = True
