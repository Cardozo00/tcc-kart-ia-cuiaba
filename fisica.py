"""
Modelo fisico do kart (massa pontual), usado pelo ambiente de treino
(environment.py), pela calibracao (ferramentas/importar_telemetria.py) e pela
validacao (ferramentas/validar_fisica.py). Um unico modulo garante que a fisica
validada contra a telemetria e exatamente a que a IA usa.

Forcas, por unidade de massa (m/s^2):

    motor(v)        forca de tracao maxima do motor nos pneus, a plena carga
    freio           forca maxima de frenagem nos pneus
    resistencia(v)  rolamento + arrasto aerodinamico = c0 + c2 * v^2,
                    SEMPRE aplicada (acelerando, freando ou em ponto morto)

    a_long = acelerador * motor(v) - resistencia(v)       (acelerador >= 0)
    a_long = -freio_pedido * freio - resistencia(v)       (freando)

Os pneus limitam a soma vetorial (tracao ou frenagem) + lateral ao circulo de
atrito de raio mu*g, com mu diferente para curvas a esquerda e a direita. As
resistencias nao passam pelos pneus e ficam fora do circulo.

Como a telemetria mede a aceleracao LIQUIDA (o que o GPS ve), a calibracao faz:
    motor(v) = aceleracao liquida medida a plena carga + resistencia(v)
    freio    = desaceleracao total medida - resistencia(v na frenagem)
Assim, a plena carga e na frenagem maxima o modelo reproduz exatamente o
medido, e as resistencias entram uma unica vez.
"""

import math

import numpy as np

G = 9.81

# referencias fisicas para o kart com piloto (o MyChron nao grava acelerador
# nem freio, entao o arrasto nao pode ser separado do motor so com o GPS)
RHO_AR = 1.15          # kg/m^3, Cuiaba (~200 m de altitude, ~30 graus C)
CDA_M2 = 0.55          # m^2, coeficiente de arrasto x area frontal kart + piloto
MASSA_KG = 175.0       # kart (~105 kg) + piloto (~70 kg)
CRR = 0.025            # coeficiente de rolamento de pneu slick no asfalto


def resistencia_referencia():
    """c0 (m/s^2) e c2 (1/m) a partir das referencias fisicas."""
    return CRR * G, 0.5 * RHO_AR * CDA_M2 / MASSA_KG


class ModeloKart:
    def __init__(self, veiculo):
        v = veiculo
        self.mu_esq = v.get("mu_esquerda", v["mu"]) * G
        self.mu_dir = v.get("mu_direita", v["mu"]) * G
        self.freio = v["brake_max"]
        self.v_max = v["v_max"]
        self.c0 = v.get("rolamento", 0.3)
        self.c2 = v.get("arrasto_c2", 0.0015)
        curva = v.get("curva_motor") or [(0.0, 0.0)]
        self._mv = np.array([p[0] for p in curva], dtype=np.float64)
        self._ma = np.array([p[1] for p in curva], dtype=np.float64)
        # esterco (modelo de bicicleta): curvatura = tan(angulo das rodas) / entre-eixos
        self.entre_eixos = v.get("entre_eixos_m", 1.05)
        self.curvatura_max = math.tan(math.radians(v.get("esterco_max_graus", 9.0))) / self.entre_eixos

    # -- forcas ---------------------------------------------------------------
    def motor(self, v):
        """Tracao maxima do motor (m/s^2) na velocidade v."""
        return float(np.interp(v, self._mv, self._ma))

    def curvatura_do_volante(self, volante):
        """Volante em [-1, 1] -> curvatura pedida (1/m): o volante gira as
        rodas ate o esterco maximo e a curvatura sai do entre-eixos,
        tan(angulo) / entre-eixos (modelo de bicicleta)."""
        return volante * self.curvatura_max

    def resistencia(self, v):
        if v <= 0.0:
            return 0.0
        return self.c0 + self.c2 * v * v

    def mu_g(self, curvatura):
        """Raio do circulo de atrito (m/s^2) para uma curva com esse sinal
        (positivo = esquerda)."""
        return self.mu_esq if curvatura >= 0 else self.mu_dir

    # -- passo de integracao (usado pelo ambiente) -----------------------------
    def passo(self, v, acelerador, curvatura_pedida):
        """Aplica o circulo de atrito e as resistencias.
        Devolve (a_long, curvatura_obtida, uso_do_grip, excesso_relativo)."""
        ay_des = v * v * curvatura_pedida
        if acelerador >= 0:
            ax_pneu = acelerador * self.motor(v)
        else:
            ax_pneu = acelerador * self.freio          # negativo
        mu = self.mu_g(curvatura_pedida)
        demanda = math.hypot(ax_pneu, ay_des)
        escala = 1.0 if demanda <= mu else mu / demanda
        a_long = ax_pneu * escala - self.resistencia(v)
        return a_long, curvatura_pedida * escala, min(demanda, mu) / mu, max(0.0, demanda - mu) / mu

    # -- velocidade limite numa trajetoria (para validacao) --------------------
    def velocidade_curva(self, curvatura):
        k = np.asarray(curvatura, dtype=np.float64)
        mu = np.where(k >= 0, self.mu_esq, self.mu_dir)
        return np.minimum(np.sqrt(mu / np.maximum(np.abs(k), 1e-6)), self.v_max)

    def perfil_limite(self, curvatura, ds, v_ini=None, fechado=True, voltas=3):
        """Perfil de velocidade quase-estacionario de um piloto perfeito sobre
        uma trajetoria dada (curvatura a cada ds metros): velocidade de curva no
        limite do circulo de atrito, aceleracao maxima do motor e frenagem
        maxima, com as resistencias. Se v_ini for dado, o primeiro ponto
        comeca nessa velocidade (trecho aberto)."""
        k = np.asarray(curvatura, dtype=np.float64)
        n = len(k)
        v = self.velocidade_curva(k).copy()
        mu = np.where(k >= 0, self.mu_esq, self.mu_dir)
        rng = range(1, n * voltas) if fechado else range(1, n)
        if v_ini is not None:
            v[0] = min(v[0], v_ini)
        for i in rng:
            a, b = i % n, (i - 1) % n
            ay = v[b] ** 2 * abs(k[b])
            pneu = math.sqrt(max(mu[b] ** 2 - ay ** 2, 0.0))
            ax = min(self.motor(v[b]), pneu) - self.resistencia(v[b])
            v[a] = min(v[a], math.sqrt(max(v[b] ** 2 + 2 * ax * ds, 0.0)))
        rng = range(n * voltas - 1, -1, -1) if fechado else range(n - 2, -1, -1)
        for i in rng:
            a, b = i % n, (i + 1) % n
            if not fechado and b == 0:
                continue
            ay = v[b] ** 2 * abs(k[b])
            pneu = math.sqrt(max(mu[b] ** 2 - ay ** 2, 0.0))
            dec = min(self.freio, pneu) + self.resistencia(v[b])
            v[a] = min(v[a], math.sqrt(v[b] ** 2 + 2 * dec * ds))
        return v
