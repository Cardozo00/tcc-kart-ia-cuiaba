"""
Coleta de metricas + geracao de graficos (PNG). Tempos de volta em segundos.
"""

import os
import time
import matplotlib
matplotlib.use("Agg")  # nao precisa de display para exportar
import matplotlib.pyplot as plt


class MetricsTracker:
    def __init__(self, reference_lap_s=None, reference_label="Piloto"):
        self.episodes = []          # numero do episodio
        self.rewards = []           # recompensa acumulada
        self.steps = []             # passos
        self.laps = []              # voltas completas
        self.best_lap_s = []        # melhor volta (s) ate o momento
        self.success = []           # 1 se >=1 volta no episodio, 0 caso contrario
        self.lap_log = []           # (episodio, tempo_s, lancada) de cada volta
        self._best_lap = None
        self.reference_lap_s = reference_lap_s
        self.reference_label = reference_label

    def log_episode(self, ep_idx, total_reward, total_steps, completed_laps, episode_laps=()):
        self.episodes.append(ep_idx)
        self.rewards.append(total_reward)
        self.steps.append(total_steps)
        self.laps.append(completed_laps)
        self.success.append(1 if completed_laps >= 1 else 0)
        for t, flying in episode_laps:
            self.lap_log.append((ep_idx, t, flying))
            if self._best_lap is None or t < self._best_lap:
                self._best_lap = t
        self.best_lap_s.append(self._best_lap)

    def summary(self):
        if not self.episodes:
            return "Sem episódios concluídos ainda."
        last = min(20, len(self.episodes))
        avg_r = sum(self.rewards[-last:]) / last
        sr = 100.0 * sum(self.success[-last:]) / last
        return f"Últimos {last} eps: {sr:.0f}% com volta | recompensa {avg_r:+.0f}"

    def export_plots(self, out_dir):
        if not self.episodes:
            return []
        os.makedirs(out_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        paths = []

        def save(fig, name):
            p = os.path.join(out_dir, f"{name}_{ts}.png")
            fig.tight_layout()
            fig.savefig(p, dpi=130)
            plt.close(fig)
            paths.append(p)

        # 1) Recompensa por episodio
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(self.episodes, self.rewards, color="#2563eb")
        ax.set_xlabel("Episódio")
        ax.set_ylabel("Recompensa acumulada")
        ax.set_title("Evolução da recompensa")
        ax.grid(alpha=0.3)
        save(fig, "recompensa")

        # 2) Voltas completas por episodio
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(self.episodes, self.laps, color="#16a34a")
        ax.set_xlabel("Episódio")
        ax.set_ylabel("Voltas completas")
        ax.set_title("Voltas por episódio")
        ax.grid(alpha=0.3, axis="y")
        save(fig, "voltas")

        # 3) Tempo de cada volta + melhor ate o momento (+ referencia do piloto)
        fig, ax = plt.subplots(figsize=(7, 4))
        if self.lap_log:
            ax.scatter([e for e, _, _ in self.lap_log], [t for _, t, _ in self.lap_log],
                       s=10, color="#94a3b8", label="voltas da IA")
        eps_best = [(e, b) for e, b in zip(self.episodes, self.best_lap_s) if b is not None]
        if eps_best:
            ax.step([e for e, _ in eps_best], [b for _, b in eps_best], where="post",
                    color="#dc2626", label="melhor volta da IA")
        if self.reference_lap_s:
            ax.axhline(self.reference_lap_s, color="#16a34a", ls="--",
                       label=f"{self.reference_label}: {self.reference_lap_s:.3f} s")
        ax.set_xlabel("Episódio")
        ax.set_ylabel("Tempo de volta (s)")
        ax.set_title("Convergência do tempo de volta")
        ax.grid(alpha=0.3)
        if self.lap_log or self.reference_lap_s:
            ax.legend()
        save(fig, "melhor_volta")

        # 4) Taxa de sucesso (janela movel 20)
        win = 20
        sr = []
        for i in range(len(self.success)):
            a = max(0, i - win + 1)
            sr.append(100.0 * sum(self.success[a:i + 1]) / (i - a + 1))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(self.episodes, sr, color="#9333ea")
        ax.set_xlabel("Episódio")
        ax.set_ylabel("Taxa de sucesso (%) - janela 20")
        ax.set_title("Taxa de sucesso (>=1 volta)")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        save(fig, "sucesso")

        return paths
