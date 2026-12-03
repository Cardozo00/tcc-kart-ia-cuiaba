"""
Referencia do piloto real para o simulador: melhor volta (tempo, tracado e
velocidade amostrados a 25 Hz), media das melhores voltas, volta ideal e
setores. Le os arquivos gerados por ferramentas/importar_telemetria.py.

O renderer usa:
    lap_s   -> melhor volta, para o placar IA x piloto
    trace   -> [(s, x, y, v), ...] para o mapa e o grafico velocidade x distancia
    t, s    -> tempo x distancia da melhor volta, para o "fantasma" do piloto e
               o delta ao vivo (quanto a IA esta a frente/atras no mesmo ponto)
"""

import csv
import json
import os

import numpy as np

TEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "telemetria")


def carregar_referencia(track_key):
    ref_path = os.path.join(TEL_DIR, "referencia_piloto.json")
    lap_path = os.path.join(TEL_DIR, "melhor_volta_piloto.csv")
    if not (os.path.exists(ref_path) and os.path.exists(lap_path)):
        return None
    with open(ref_path, encoding="utf-8") as f:
        ref = json.load(f)
    if ref.get("pista") != track_key:
        return None   # a telemetria e de outro tracado
    t, s, x, y, v = [], [], [], [], []
    with open(lap_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t.append(float(row["t_s"]))
            s.append(float(row["s_m"]))
            x.append(float(row["x_local_m"]))
            y.append(float(row["y_local_m"]))
            v.append(float(row["v_kmh"]) / 3.6)
    t, s = np.array(t), np.array(s)
    # s monotono (o GPS as vezes "volta" alguns cm parado no grid)
    s = np.maximum.accumulate(s)
    return {
        "name": ref["piloto"].title(),
        "lap_s": ref["melhor_volta_s"],
        "media5_s": ref["media_5_melhores_s"],
        "ideal_s": ref["volta_ideal_s"],
        "setores_m": ref["setores_limites_m"],
        "setores_s": ref["setores_melhor_volta_s"],
        "kart": ref.get("kart", ""),
        "data": ref.get("data", ""),
        "trace": list(zip(s.tolist(), x, y, v)),
        "t": t,
        "s": s,
        "x": np.array(x),
        "y": np.array(y),
    }
