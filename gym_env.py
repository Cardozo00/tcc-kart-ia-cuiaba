"""
Wrapper Gymnasium em torno do KartEnv.

- observation_space: Box(18,) - velocidade, posicao lateral, erro de rumo e a
  geometria da pista a frente (ver environment.OBS_LABELS).
- action_space:
    continuous=False -> Discrete(21) (DQN)
    continuous=True  -> Box(2,) [volante, acelerador/freio] em [-1, 1] (PPO)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from environment import KartEnv, N_ACTIONS, OBS_DIM
from vehicles import DEFAULT_VEHICLE


class KartGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, base_env=None, track=None, vehicle_key=DEFAULT_VEHICLE, continuous=False, seed=None):
        super().__init__()
        if base_env is not None:
            self.env = base_env
        else:
            if track is None:
                raise ValueError("Forneca 'base_env' ou 'track'.")
            self.env = KartEnv(track, vehicle_key=vehicle_key, seed=seed)

        self.continuous = continuous
        if continuous:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.env.reset(seed=seed)
        return self._to_box(obs), {}

    def step(self, action):
        if not self.continuous:
            action = int(action)
        obs, reward, done, info = self.env.step(action)
        truncated = bool(info["time_up"])
        terminated = bool(done and not truncated)
        return self._to_box(obs), float(reward), terminated, truncated, info

    def render(self):
        return None

    def close(self):
        pass

    @staticmethod
    def _to_box(obs_dict):
        return np.clip(obs_dict["vec"], -5.0, 5.0)
