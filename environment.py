"""
Ambiente de simulacao do kart no tracado do piloto do Kartodromo de Cuiaba.

API: reset() -> obs, step(action) -> (obs, reward, done, info).

Unidades SI: metros, segundos, m/s. Integracao a 20 Hz (DT = 0,05 s), de modo
que o tempo de volta sai direto em segundos e pode ser comparado com o do
piloto.

Largada como na vida real: o piloto da uma volta de aquecimento e so entao
abre a volta rapida, cruzando a linha ja em alta velocidade. Aqui todo
episodio comeca na SAIDA DA ULTIMA CURVA, no inicio da reta principal (~87 m
antes da linha), com a velocidade, a posicao e a direcao que o piloto tinha
ali na melhor volta. O kart acelera pela reta e o cronometro SO ABRE quando ele
cruza a linha de chegada; a volta cronometrada e, portanto, lancada, como a
do piloto. Se o kart sai da pista, o episodio acaba e ele volta para a saida
da ultima curva.

Fisica (fisica.py): massa pontual com circulo de atrito, motor, freio e
resistencias calibrados pela telemetria. O volante gira as rodas (ate
DIMENSOES["esterco_max_graus"]) e a curvatura sai do entre-eixos do kart.

A acao pode ser:
- int: indice em ACTIONS (DQN, 21 acoes discretas);
- array [volante, acelerador] em [-1, 1] (PPO, acoes continuas).

A observacao da rede (vetor de 18 numeros) descreve o estado do kart e a
geometria da pista a frente, que e o que o piloto conhece de cor. A trajetoria
ideal e a do piloto nunca entram na observacao.
"""

import math
import time

import numpy as np

from fisica import ModeloKart
from vehicles import VEHICLES, DEFAULT_VEHICLE


DT = 0.05

# --- Acoes discretas (DQN): (volante, acelerador) ----------------------------
# Volante positivo = esquerda. Os niveis intermediarios sao pequenos porque as
# curvas rapidas da pista (raio 30-40 m) pedem so 15-25% do esterco maximo.
STEER_LEVELS = (1.0, 0.4, 0.15, 0.0, -0.15, -0.4, -1.0)
STEER_NAMES = ("E3", "E2", "E1", "0", "D1", "D2", "D3")
THROTTLE_LEVELS = (1.0, 0.0, -1.0)
ACTIONS = [(st, th) for th in THROTTLE_LEVELS for st in STEER_LEVELS]
N_ACTIONS = len(ACTIONS)

# --- Observacao --------------------------------------------------------------
LOOKAHEAD = np.array([3.0, 8.0, 15.0, 25.0, 40.0, 60.0])
BRAKE_HORIZON = np.arange(2.0, 90.0, 3.0)
KAPPA_SCALE = 0.1  # curvatura normalizada: raio de 10 m -> 1,0
OBS_DIM = 4 + 2 * len(LOOKAHEAD) + 2
OBS_LABELS = (
    ["vel", "lateral", "sen ψ", "cos ψ"]
    + [f"v{int(d)}m" for d in LOOKAHEAD]
    + [f"κ{int(d)}m" for d in LOOKAHEAD]
    + ["v min", "frear"]
)


def _norm_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def ponto_de_largada(track):
    """s (m) da saida da ultima curva, inicio da reta principal."""
    return float(track.curves[-1]["s_fim"]) if track.curves else track.length - 90.0


def estado_do_piloto(track, s_alvo):
    """Como o piloto passou pelo ponto s_alvo da pista na melhor volta:
    (velocidade m/s, desvio lateral m, desvio de rumo rad). None se nao houver
    telemetria deste tracado."""
    from piloto import carregar_referencia
    ref = carregar_referencia(track.key)
    if ref is None:
        return None
    s_p = ref["s"]
    v_p = np.array([q[3] for q in ref["trace"]])
    x = float(np.interp(s_alvo, s_p, ref["x"]))
    y = float(np.interp(s_alvo, s_p, ref["y"]))
    xa, ya = float(np.interp(s_alvo + 3, s_p, ref["x"])), float(np.interp(s_alvo + 3, s_p, ref["y"]))
    _, s0, n0 = track.project(x, y)
    i = int(np.searchsorted(track.s, s0)) % track.n
    rumo = math.atan2(ya - y, xa - x)
    return float(np.interp(s_alvo, s_p, v_p)), float(n0), _norm_angle(rumo - float(track.tangent[i]))


# --- Ambiente ----------------------------------------------------------------
class KartEnv:
    # Recompensa: metros percorridos ao longo da pista. Com passo de tempo fixo,
    # maximizar o progresso e o mesmo que minimizar o tempo de volta.
    PROGRESS_REWARD = 1.0
    LAP_BONUS = 200.0
    # sair da pista encerra o episodio (perde o resto da recompensa) e custa
    # mais 100. Com -400 a rede ficava mais cautelosa e mais lenta (melhor
    # volta media 0,74 s pior em 3 sementes; ver README)
    OFFTRACK_PENALTY = -100.0
    GRIP_PENALTY = 0.05           # por passo, proporcional ao excesso de demanda de grip

    EPISODE_MAX_TIME_S = 300.0    # ~8 voltas por episodio
    STALL_SPEED = 1.0             # m/s; abaixo disso por STALL_TIME_S, o kart "morreu"
    STALL_TIME_S = 3.0

    def __init__(self, track, vehicle_key=DEFAULT_VEHICLE, seed=None, max_time_s=None):
        self.track = track
        self.vehicle_key = vehicle_key
        self.vehicle = VEHICLES[vehicle_key]
        self.fisica = ModeloKart(self.vehicle)
        self.BRAKE = self.fisica.freio
        self.MAX_SPEED = self.fisica.v_max
        self.dt = DT
        self.max_time_s = max_time_s or self.EPISODE_MAX_TIME_S
        self.max_steps = int(round(self.max_time_s / self.dt))
        # delay opcional por step (s): desacelera o treino do SB3 na tela
        self.step_delay = 0.0
        self.rng = np.random.default_rng(seed)

        # largada na saida da ultima curva, como o piloto passou por ali
        self.s_largada = ponto_de_largada(track)
        est = estado_do_piloto(track, self.s_largada)
        if est is None:
            est = (float(self._corner_speed(track.kappa_at(self.s_largada))) * 0.9, 0.0, 0.0)
        self.v_largada, self.n_largada, self.rumo_largada = est

        # melhores voltas sobrevivem ao reset (sao da sessao inteira)
        self.best_lap_s = None
        self.best_lap_trace = None
        self.lap_history = []   # (tempo_s, lancada) de todas as voltas da sessao
        self.reset()

    # -- ciclo do episodio -----------------------------------------------------
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        tr = self.track
        p = tr.pos_at(self.s_largada)
        i0 = int(np.searchsorted(tr.s, self.s_largada)) % tr.n
        nx, ny = tr.normal[i0]
        self.x = float(p[0] + nx * self.n_largada)
        self.y = float(p[1] + ny * self.n_largada)
        self.heading = _norm_angle(float(tr.tangent[i0]) + self.rumo_largada)
        self.speed = min(self.v_largada, self.MAX_SPEED)
        self.idx, self.s_on, self.n_lat = tr.project(self.x, self.y)

        self.kappa_cmd = 0.0
        self.last_action = (0.0, 0.0)
        self.grip_use = 0.0
        self.steps = 0
        self.time_s = 0.0
        self.progress_m = 0.0
        self.completed_laps = 0
        self.off_track = False
        self.stalled = False
        self.stall_s = 0.0
        self.episode_best_lap_s = None
        self.last_lap_s = None
        self.episode_laps = []

        # cronometro fechado: so abre quando o kart cruza a linha de chegada
        self.lap_timing = False
        self.lap_flying = False
        self.lap_time_s = 0.0
        self.lap_dist = 0.0
        self.lap_trace = []
        return self._observe()

    def step(self, action):
        if isinstance(action, (int, np.integer)):
            steer, throttle = ACTIONS[int(action)]
        else:
            a = np.asarray(action, dtype=np.float64).reshape(-1)
            steer = float(np.clip(a[0], -1.0, 1.0))
            throttle = float(np.clip(a[1], -1.0, 1.0))
        self.last_action = (steer, throttle)

        v = self.speed
        kappa_req = self.fisica.curvatura_do_volante(steer)
        # motor/freio e curva dividem o circulo de atrito dos pneus; rolamento e
        # arrasto sao aplicados sempre, uma unica vez (ver fisica.py)
        ax, self.kappa_cmd, self.grip_use, excess = self.fisica.passo(v, throttle, kappa_req)
        new_v = min(max(v + ax * self.dt, 0.0), self.MAX_SPEED)
        v_mid = 0.5 * (v + new_v)
        self.heading = _norm_angle(self.heading + v_mid * self.kappa_cmd * self.dt)
        self.x += math.cos(self.heading) * v_mid * self.dt
        self.y += math.sin(self.heading) * v_mid * self.dt
        self.speed = new_v

        self.steps += 1
        self.time_s += self.dt
        if self.lap_timing:
            self.lap_time_s += self.dt

        tr = self.track
        s_prev = self.s_on
        self.idx, self.s_on, self.n_lat = tr.project(self.x, self.y, self.idx)
        ds = float(tr.wrap_ds(self.s_on - s_prev))
        self.progress_m += ds
        self.lap_dist += ds

        reward = self.PROGRESS_REWARD * ds - self.GRIP_PENALTY * excess
        lap_done = None
        crossed = ds > 0 and s_prev % tr.length > tr.length - 30.0 and self.s_on < 30.0
        if crossed:
            lap_done = self._on_line_crossed()
            if lap_done is not None:
                reward += self.LAP_BONUS
        if self.lap_timing:
            self.lap_trace.append((self.lap_dist, self.x, self.y, self.speed))

        done = False
        # fora da pista: o centro do kart passou da linha branca, ou seja, mais
        # da metade da largura do kart (0,70 m) ja esta fora do asfalto
        if abs(self.n_lat) > float(tr.half_width_at(self.s_on)):
            reward += self.OFFTRACK_PENALTY
            self.off_track = True
            done = True
        # parado na pista: sem isso, "nao andar" (recompensa 0) vira um otimo
        # local mais seguro que arriscar a penalidade de sair da pista
        self.stall_s = self.stall_s + self.dt if self.speed < self.STALL_SPEED else 0.0
        if self.stall_s >= self.STALL_TIME_S:
            reward += self.OFFTRACK_PENALTY
            self.stalled = True
            done = True
        time_up = self.steps >= self.max_steps
        if time_up:
            done = True

        info = {
            "completed_laps": self.completed_laps,
            "lap_time_s": lap_done,
            "episode_best_lap_s": self.episode_best_lap_s,
            "off_track": self.off_track,
            "stalled": self.stalled,
            "time_up": time_up and not (self.off_track or self.stalled),
            "speed": self.speed,
            "progress_m": self.progress_m,
            "progress_pct": 100.0 * self.lap_dist / tr.length if self.lap_timing else 0.0,
        }
        if done:
            info["episode_laps"] = list(self.episode_laps)
        if self.step_delay > 0.0:
            time.sleep(self.step_delay)
        return self._observe(), reward, done, info

    def _on_line_crossed(self):
        """Passou pela linha de chegada. Fecha a volta em andamento (se valida)
        e abre a proxima. Retorna o tempo da volta fechada ou None."""
        tr = self.track
        lap_s = None
        overshoot = self.s_on / max(self.speed, 1e-3)
        # exige ~uma volta inteira de distancia para nao valer "atalho"
        if self.lap_timing and self.lap_dist >= 0.95 * tr.length:
            # interpola o instante exato em que cruzou s = 0
            lap_s = self.lap_time_s - overshoot
            self.completed_laps += 1
            self.last_lap_s = lap_s
            self.episode_laps.append((lap_s, self.lap_flying))
            self.lap_history.append((lap_s, self.lap_flying))
            if self.episode_best_lap_s is None or lap_s < self.episode_best_lap_s:
                self.episode_best_lap_s = lap_s
            if self.best_lap_s is None or lap_s < self.best_lap_s:
                self.best_lap_s = lap_s
                self.best_lap_trace = list(self.lap_trace)
        # abre (ou reabre) o cronometro na linha
        self.lap_timing = True
        self.lap_time_s = overshoot
        self.lap_flying = self.speed > 10.0
        self.lap_dist = self.s_on
        self.lap_trace = []
        return lap_s

    # -- auxiliares ------------------------------------------------------------
    def _corner_speed(self, kappa):
        return self.fisica.velocidade_curva(kappa)

    def heading_error(self):
        return _norm_angle(self.heading - float(self.track.tangent[self.idx]))

    # -- observacao ------------------------------------------------------------
    def _observe(self):
        tr = self.track
        s = self.s_on % tr.length
        hw = float(tr.half_width_at(s))
        n_norm = self.n_lat / max(hw, 1e-3)
        psi_e = self.heading_error()

        k_ahead = tr.kappa_at(s + LOOKAHEAD)
        v_safe = self._corner_speed(k_ahead) / self.MAX_SPEED
        k_signed = np.clip(k_ahead / KAPPA_SCALE, -3.0, 3.0)

        # margem de frenagem: quanto a velocidade atual passa da maior velocidade
        # da qual ainda da para frear a tempo para tudo que vem pela frente.
        # Desaceleracao disponivel = freio dos pneus + resistencias (na velocidade
        # de curva, o menor valor durante a frenagem)
        v_curve = self._corner_speed(tr.kappa_at(s + BRAKE_HORIZON))
        decel = self.BRAKE + self.fisica.c0 + self.fisica.c2 * v_curve ** 2
        v_allowed = min(self.MAX_SPEED, float(np.min(np.sqrt(v_curve ** 2 + 2.0 * decel * BRAKE_HORIZON))))
        brake_margin = (self.speed - v_allowed) / self.MAX_SPEED

        vec = np.empty(OBS_DIM, dtype=np.float32)
        vec[0] = self.speed / self.MAX_SPEED
        vec[1] = n_norm
        vec[2] = math.sin(psi_e)
        vec[3] = math.cos(psi_e)
        vec[4:10] = v_safe
        vec[10:16] = k_signed
        vec[16] = v_safe.min()
        vec[17] = brake_margin
        return {
            "vec": vec,
            "speed": self.speed,
            "heading_err": psi_e,
            "lateral": self.n_lat,
        }
