"""
O kart do piloto (BRAVAR): medidas reais e parametros fisicos calibrados pela
telemetria do MyChron (data/telemetria/calibracao_kart.json, gerado por
ferramentas/importar_telemetria.py).

Medidas (m):
- comprimento 1,90; largura 1,40 (de pneu a pneu); entre-eixos 1,05.
- O entre-eixos define o esterco (modelo de bicicleta): curvatura =
  tan(angulo das rodas) / entre-eixos.
- A largura define o limite de pista: o kart esta fora quando mais da metade
  dele (0,70 m) passa da linha branca, ou seja, quando o centro passa da linha.

Parametros fisicos (SI) usados por fisica.py:
- mu_esquerda / mu_direita: aderencia sustentada por sentido de curva, em g
- curva_motor: tracao maxima do motor por velocidade [(v, a), ...]
- rolamento, arrasto_c2: resistencias c0 + c2*v^2 (m/s^2), sempre aplicadas
- brake_max: forca maxima de frenagem nos pneus (m/s^2)
- v_max: velocidade em que a aceleracao liquida zera
"""

import json
import os

CALIBRACAO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "telemetria", "calibracao_kart.json")

DIMENSOES = {
    "comprimento_m": 1.90,
    "largura_m": 1.40,
    "entre_eixos_m": 1.05,
    # angulo maximo das rodas usado na simulacao: a curva mais fechada do
    # tracado (raio ~12 m) pede ~5 graus; 9 graus da curvatura maxima de
    # ~0,15 1/m (raio de 6,6 m)
    "esterco_max_graus": 9.0,
}

VISUAL = {
    "color": (234, 88, 12),
    "accent": (250, 250, 250),
    "wheel_color": (20, 20, 22),
}


def _kart_piloto():
    if not os.path.exists(CALIBRACAO):
        raise FileNotFoundError(
            f"Calibracao do kart nao encontrada ({CALIBRACAO}). Rode: python ferramentas/importar_telemetria.py")
    with open(CALIBRACAO, encoding="utf-8") as f:
        cal = json.load(f)
    return {
        "mu": cal["mu"],
        "mu_esquerda": cal["mu_esquerda"],
        "mu_direita": cal["mu_direita"],
        "brake_max": cal["brake_max"],
        "v_max": cal["v_max"],
        "curva_motor": [tuple(p) for p in cal["curva_motor"]],
        "rolamento": cal["rolamento"],
        "arrasto_c2": cal["arrasto_c2"],
        **DIMENSOES,
        **VISUAL,
    }


DEFAULT_VEHICLE = "kart_piloto"
VEHICLES = {DEFAULT_VEHICLE: _kart_piloto()}
