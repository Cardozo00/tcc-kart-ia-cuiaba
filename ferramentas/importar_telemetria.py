"""
Importa a telemetria do piloto (arquivos .xrk do MyChron) para o simulador.

1. Le as sessoes, com o GPS ja registrado ao asfalto do projeto.
2. Projeta o GPS na linha central do tracado do piloto (s ao longo da pista,
   n lateral) e recronometra TODAS as voltas na linha de largada do simulador
   (s = 0), interpolando o instante de cruzamento entre dois fixes de GPS
   (25 Hz). Assim todas as sessoes ficam comparaveis, inclusive a 0515, em que o
   MyChron usou outra linha de cronometragem.
3. Classifica as voltas (completa, sem atalho, sem passar pelo box).
4. Calibra os parametros fisicos do kart a partir das voltas validas:
   aderencia (aceleracao combinada), frenagem, curva de aceleracao por
   velocidade e velocidade maxima.

Saidas em data/telemetria/:
    voltas_piloto.csv          todas as voltas, com setores e validade
    melhor_volta_piloto.csv    a melhor volta, amostra a amostra (25 Hz)
    referencia_piloto.json     resumo usado pelo simulador
    calibracao_kart.json       parametros do kart calibrados
e a figura exports/telemetria_piloto.png.

Uso:
    python ferramentas/importar_telemetria.py
"""

import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from telemetria_xrk import carregar_sessoes  # noqa: E402
from tracks import get_track, DEFAULT_TRACK  # noqa: E402

TEL_DIR = os.path.join(ROOT, "data", "telemetria")
EXPORTS = os.path.join(ROOT, "exports")
G = 9.81


def _smooth(a, w):
    w = max(1, int(w) | 1)
    k = np.ones(w) / w
    return np.convolve(np.pad(a, (w // 2, w // 2), mode="edge"), k, mode="valid")


def projetar_sessao(ses, tr):
    """s (progresso continuo ao longo da pista, em m), n (lateral) e meia
    largura da pista em cada fix de GPS da sessao."""
    n_pts = len(ses.t)
    s_loc = np.empty(n_pts)
    lat = np.empty(n_pts)
    hint = None
    for i in range(n_pts):
        if hint is None:
            hint, s, n = tr.project(float(ses.x[i]), float(ses.y[i]))
        else:
            hint, s, n = tr.project(float(ses.x[i]), float(ses.y[i]), hint, back=8, fwd=30)
            if abs(n) > 15.0:       # box / fora da pista: refaz a busca global
                hint, s, n = tr.project(float(ses.x[i]), float(ses.y[i]))
        s_loc[i] = s
        lat[i] = n
    prog = np.concatenate([[0.0], np.cumsum(tr.wrap_ds(np.diff(s_loc)))]) + s_loc[0]
    hw = tr.half_width_at(s_loc)
    return s_loc, prog, lat, hw


def voltas_por_linha(ses, tr, s_loc, prog, lat, hw, setores):
    """Recorta as voltas pelos cruzamentos da linha s = 0 (progresso multiplo
    de L), com o instante interpolado."""
    L = tr.length
    t = ses.t
    k0 = int(np.ceil(prog.min() / L))
    k1 = int(np.floor(prog.max() / L))
    cruz = []
    for k in range(k0, k1 + 1):
        alvo = k * L
        idx = np.nonzero((prog[:-1] < alvo) & (prog[1:] >= alvo))[0]
        if len(idx):
            i = idx[0]
            f = (alvo - prog[i]) / (prog[i + 1] - prog[i])
            cruz.append((k, t[i] + f * (t[i + 1] - t[i])))
    voltas = []
    for (ka, ta), (kb, tb) in zip(cruz[:-1], cruz[1:]):
        if kb != ka + 1:
            continue
        m = (t >= ta) & (t <= tb)
        if m.sum() < 10:
            continue
        excesso = float(np.max(np.abs(lat[m]) - hw[m]))
        dist_gps = float(np.sum(np.hypot(np.diff(ses.x[m]), np.diff(ses.y[m]))))
        tempos_set = []
        for sb in setores[1:]:
            alvo = ka * L + sb
            tempos_set.append(float(np.interp(alvo, prog[m], t[m])) if prog[m][-1] >= alvo else np.nan)
        marcos = [ta] + tempos_set + [tb]
        voltas.append({
            "sessao": ses.nome, "arquivo": os.path.basename(ses.path), "data": ses.data, "hora": ses.hora,
            "t_ini": ta, "t_fim": tb, "tempo_s": tb - ta, "excesso_borda_m": excesso,
            "distancia_gps_m": dist_gps, "mascara": m, "k": ka,
            "setores_s": [marcos[j + 1] - marcos[j] for j in range(len(marcos) - 1)],
        })
    return voltas


# sessoes usadas para calibrar; as demais ficam para a validacao independente
# (ferramentas/validar_fisica.py)
SESSOES_CALIBRACAO = ("0514", "0515", "0516")
JANELA_SUSTENTADA_S = 0.5     # nivel mantido por pelo menos 0,5 s
PERCENTIL_EVENTOS = 90        # dos eventos (curvas / frenagens) de todas as voltas
TAXA_HZ = 25.0


def _min_movel(x, w):
    if len(x) < w:
        return np.array([])
    jan = np.lib.stride_tricks.sliding_window_view(x, w)
    return jan.min(axis=1)


def eventos_sustentados(sinal, limiar, w):
    """Para cada trecho continuo em que `sinal` passa de `limiar` por pelo menos
    w amostras, o maior nivel que se manteve por w amostras seguidas (maximo
    do minimo movel). Um pico isolado de uma amostra nao conta."""
    acima = sinal > limiar
    bordas = np.flatnonzero(np.diff(np.r_[0, acima.astype(int), 0]))
    out = []
    for a, b in zip(bordas[::2], bordas[1::2]):
        if b - a >= w:
            out.append(float(_min_movel(sinal[a:b], w).max()))
    return out


def calibrar(amostras, sessoes):
    """Parametros do kart a partir das voltas validas das sessoes de calibracao.

    - Aderencia: nivel SUSTENTADO, nao o pico. Em cada curva de cada volta,
      o maior valor da aceleracao combinada mantido por 0,5 s; mu de cada lado
      = percentil 90 desses eventos (o que o piloto repete nas suas melhores
      curvas, e nao um pico de uma amostra).
    - Resistencias (rolamento + arrasto): referencias fisicas (fisica.py). Sem
      sensor de acelerador e freio, o GPS nao separa o arrasto do motor.
    - Motor: envelope da aceleracao LIQUIDA a plena carga (percentil 95 por
      faixa de 1 m/s, ajuste a0 - c*v^2) + resistencias.
    - Freio: desaceleracao total sustentada por 0,5 s (percentil 90 das
      frenagens) - resistencias na velocidade de cada amostra."""
    from fisica import resistencia_referencia
    c0, c2 = resistencia_referencia()
    w = int(round(JANELA_SUSTENTADA_S * TAXA_HZ))
    ev = {"esq": [], "dir": [], "freio": [], "esq_pico": [], "dir_pico": []}
    for a in amostras:
        comb = np.hypot(a["alat"], a["alon"])
        ev["esq"] += eventos_sustentados(np.where(a["alat"] > 0, comb, 0.0), 0.8 * G, w)
        ev["dir"] += eventos_sustentados(np.where(a["alat"] < 0, comb, 0.0), 0.8 * G, w)
        freio_pneu = -a["alon"] - (c0 + c2 * a["v"] ** 2)          # tira as resistencias
        ev["freio"] += eventos_sustentados(np.where(a["alon"] < -2.5, freio_pneu, 0.0), 0.0, w)
    mu_esq = float(np.percentile(ev["esq"], PERCENTIL_EVENTOS)) / G
    mu_dir = float(np.percentile(ev["dir"], PERCENTIL_EVENTOS)) / G
    freio = float(np.percentile(ev["freio"], PERCENTIL_EVENTOS))

    v = np.concatenate([a["v"] for a in amostras])
    alat = np.concatenate([a["alat"] for a in amostras])
    alon = np.concatenate([a["alon"] for a in amostras])
    comb = np.hypot(alat, alon)
    # aceleracao liquida a plena carga: percentil 95 de a_lon por faixa de
    # velocidade, so em trechos quase retos (lateral < 0,6 g). Na saida das
    # curvas o pneu ainda carrega forca lateral e limita a tracao (isso o
    # circulo de atrito do modelo ja faz); misturar esses trechos subestima o motor.
    tabela = []
    reto = np.abs(alat) < 0.6 * G
    for lo in np.arange(10.0, 32.0, 1.0):
        sel = (v >= lo) & (v < lo + 1.0) & reto
        if sel.sum() >= 80:
            tabela.append((lo + 0.5, float(np.percentile(alon[sel], 95))))
    tv = np.array([p[0] for p in tabela])
    ta = np.array([p[1] for p in tabela])
    A = np.stack([np.ones_like(tv), -tv ** 2], axis=1)
    a0, c = np.linalg.lstsq(A, ta, rcond=None)[0]
    # sem evidencia de limitador de giro: a velocidade maxima e onde a
    # aceleracao liquida zera (motor = resistencias)
    v_max = float(np.sqrt(a0 / c))
    a_baixa = float(min(a0 - c * 12.0 ** 2, np.max(ta) * 1.05))
    curva_motor, curva_liq = [], []
    for vv in list(np.arange(0.0, v_max, 1.0)) + [v_max]:
        liq = max(0.0, min(a0 - c * vv * vv, a_baixa))
        curva_liq.append([round(float(vv), 2), round(liq, 3)])
        curva_motor.append([round(float(vv), 2), round(liq + c0 + c2 * vv * vv, 3)])

    razoes, rpm_max = [], 0.0
    for ses in sessoes:
        if ses.rpm is None:
            continue
        r = np.interp(ses.t, ses.rpm[0], ses.rpm[1])
        sel = (ses.v > 12) & (r > 2500)
        razoes.append(r[sel] / ses.v[sel])
        rpm_max = max(rpm_max, float(np.percentile(r, 99.99)))
    razao = float(np.median(np.concatenate(razoes))) if razoes else None
    pot_kw = [round(float((a_m) * vv * 175.0 / 1000), 1) for vv, a_m in curva_motor[::5]]
    return {
        "mu": round(max(mu_esq, mu_dir), 3),
        "mu_esquerda": round(mu_esq, 3),
        "mu_direita": round(mu_dir, 3),
        "brake_max": round(freio, 3),
        "v_max": round(v_max, 3),
        "accel_max": round(a_baixa, 3),
        "rolamento": round(c0, 4),
        "arrasto_c2": round(c2, 6),
        "curva_motor": curva_motor,
        "curva_aceleracao": curva_liq,
        "sessoes_calibracao": list(SESSOES_CALIBRACAO),
        "ajuste_aceleracao": {"a0_m_s2": round(float(a0), 4), "c_1_por_m": round(float(c), 6),
                              "pontos": [[round(x, 2), round(y, 3)] for x, y in tabela]},
        "estatisticas": {
            "eventos": {"curvas_esquerda": len(ev["esq"]), "curvas_direita": len(ev["dir"]),
                        "frenagens": len(ev["freio"])},
            "sustentado_0_5s_g": {
                lado: {p: round(float(np.percentile(ev[lado], p)) / G, 3) for p in (50, 75, 90)}
                for lado in ("esq", "dir")},
            "freio_sustentado_m_s2": {p: round(float(np.percentile(ev["freio"], p)), 3) for p in (50, 75, 90)},
            "pico_p99_g": {"esquerda": round(float(np.percentile(comb[alat > 0], 99)) / G, 3),
                           "direita": round(float(np.percentile(comb[alat < 0], 99)) / G, 3)},
            "desaceleracao_total_p99_5_m_s2": round(float(-np.percentile(alon, 0.5)), 3),
            "velocidade_max_kmh": round(float(np.max(v)) * 3.6, 1),
            "rpm_por_m_s": round(razao, 2) if razao else None,
            "rpm_max": round(rpm_max),
            "potencia_motor_estimada_kw_a_cada_5_m_s": pot_kw,
            "amostras": int(len(v)),
        },
        "metodo": (
            "Sessoes de calibracao: " + ", ".join(SESSOES_CALIBRACAO) + " (as outras ficam para validacao). "
            "Velocidade Doppler do GPS (25 Hz) suavizada; a_lat = v * taxa de guinada; a_lon = dv/dt. "
            "mu por lado = percentil 90, entre todas as curvas de todas as voltas, do maior nivel de aceleracao "
            "combinada mantido por 0,5 s. Resistencias = rolamento Crr*g + arrasto 0,5*rho*CdA/m*v^2 "
            "(referencias fisicas em fisica.py). Motor = envelope da aceleracao liquida a plena carga "
            "em trechos quase retos (lateral < 0,6 g; percentil 95 por faixa de 1 m/s, ajuste a0 - c*v^2) "
            "+ resistencias. Freio = percentil 90 da "
            "desaceleracao total mantida por 0,5 s nas frenagens, menos as resistencias. v_max = onde a "
            "aceleracao liquida zera."),
    }


def recortar_voltas(tr, verbose=True):
    """Le as sessoes, recorta as voltas na linha s = 0 e classifica. Devolve
    (sessoes, todas as voltas, voltas validas da mais rapida para a mais lenta)."""
    L = tr.length
    setores = [0.0, round(L / 3, 1), round(2 * L / 3, 1)]
    sessoes = carregar_sessoes()
    todas = []
    for ses in sessoes:
        s_loc, prog, lat, hw = projetar_sessao(ses, tr)
        vs = voltas_por_linha(ses, tr, s_loc, prog, lat, hw, setores)
        for v in vs:
            v["_ses"] = ses
            v["_s"] = s_loc
            v["_lat"] = lat
        # tempo oficial do MyChron, quando a linha dele coincide com a nossa
        for v in vs:
            v["tempo_mychron_s"] = None
            for vm in ses.voltas:
                if abs(vm.t_fim - v["t_fim"]) < 0.5 and abs(vm.tempo_s - v["tempo_s"]) < 0.5:
                    v["tempo_mychron_s"] = vm.tempo_s
        todas += vs
        if verbose:
            print(f"[sessao {ses.nome}] {len(vs)} voltas completas recortadas na linha s = 0")

    tempos = np.array([v["tempo_s"] for v in todas])
    t_ref = float(np.median(tempos))
    for v in todas:
        v["valida"], v["motivo"] = True, ""
        if v["excesso_borda_m"] > 2.5:
            v["valida"], v["motivo"] = False, f"saiu do traçado ({v['excesso_borda_m']:.1f} m além da borda)"
        elif v["tempo_s"] > 1.15 * t_ref:
            v["valida"], v["motivo"] = False, "lenta / passou pelo box"
    validas = sorted([v for v in todas if v["valida"]], key=lambda v: v["tempo_s"])
    return sessoes, todas, validas, setores


def dinamica_volta(v):
    """Velocidade, aceleracao lateral e longitudinal de uma volta (GPS suavizado)."""
    ses, m = v["_ses"], v["mascara"]
    t = ses.t[m]
    e = _smooth(ses.v[m] * np.cos(ses.rumo[m]), 5)
    nn = _smooth(ses.v[m] * np.sin(ses.rumo[m]), 5)
    vel = np.hypot(e, nn)
    psi = np.unwrap(np.arctan2(nn, e))
    alat = vel * np.gradient(_smooth(psi, 5), t)
    alon = np.gradient(_smooth(vel, 7), t)
    return {"t": t, "v": vel, "alat": alat, "alon": alon, "sessao": v["sessao"]}


def main():
    os.makedirs(TEL_DIR, exist_ok=True)
    os.makedirs(EXPORTS, exist_ok=True)
    tr = get_track(DEFAULT_TRACK)
    L = tr.length
    sessoes, todas, validas, setores = recortar_voltas(tr)
    melhor = validas[0]

    # concordancia com o cronometro do MyChron
    dif = [v["tempo_s"] - v["tempo_mychron_s"] for v in validas if v["tempo_mychron_s"] is not None]
    print(f"[cronometragem] {len(validas)} voltas validas; GPS x MyChron (mesma linha): "
          f"{len(dif)} voltas, diferenca media {np.mean(dif) * 1000:+.1f} ms, max {np.max(np.abs(dif)) * 1000:.1f} ms")

    # amostras por volta (para calibracao e exportacao)
    amostras = [dinamica_volta(v) for v in validas]
    amostras_cal = [a for a in amostras if a["sessao"] in SESSOES_CALIBRACAO]
    sessoes_cal = [ss for ss in sessoes if ss.nome in SESSOES_CALIBRACAO]
    cal = calibrar(amostras_cal, sessoes_cal)
    cal["fonte"] = (f"{len(amostras_cal)} voltas validas das sessoes {', '.join(SESSOES_CALIBRACAO)} "
                    f"(de {len(validas)} validas em {len(sessoes)} sessoes) do MyChron "
                    f"({sessoes[0].piloto} / kart {sessoes[0].kart}, {sessoes[0].data})")
    with open(os.path.join(TEL_DIR, "calibracao_kart.json"), "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=1, ensure_ascii=False)
    print(f"[calibracao] {len(amostras_cal)} voltas de {', '.join(SESSOES_CALIBRACAO)} | mu sustentado: "
          f"esquerda {cal['mu_esquerda']:.2f} g, direita {cal['mu_direita']:.2f} g | resistencias "
          f"{cal['rolamento']:.3f} + {cal['arrasto_c2']:.5f} v^2 | freio (pneus) = {cal['brake_max']:.2f} m/s2 "
          f"({cal['brake_max'] / G:.2f} g), aceleracao = {cal['accel_max']:.2f} m/s2 em baixa, "
          f"v_max = {cal['v_max'] * 3.6:.1f} km/h")

    # ---- exportacoes
    with open(os.path.join(TEL_DIR, "voltas_piloto.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sessao", "arquivo", "data", "hora", "volta_na_sessao", "tempo_s", "tempo_mychron_s",
                    "setor1_s", "setor2_s", "setor3_s", "vmax_kmh", "vmin_kmh", "valida", "motivo"])
        for ses in sessoes:
            vs = sorted([v for v in todas if v["_ses"] is ses], key=lambda v: v["t_ini"])
            for j, v in enumerate(vs, start=1):
                vv = ses.v[v["mascara"]] * 3.6
                w.writerow([v["sessao"], v["arquivo"], v["data"], v["hora"], j, f"{v['tempo_s']:.3f}",
                            f"{v['tempo_mychron_s']:.3f}" if v["tempo_mychron_s"] else "",
                            *[f"{x:.3f}" for x in v["setores_s"]], f"{vv.max():.1f}", f"{vv.min():.1f}",
                            "sim" if v["valida"] else "nao", v["motivo"]])

    def amostrar(v):
        ses, m = v["_ses"], v["mascara"]
        t = ses.t[m] - v["t_ini"]
        s = (np.concatenate([[0.0], np.cumsum(tr.wrap_ds(np.diff(v["_s"][m])))]) + v["_s"][m][0])
        s = s - s[0] + tr.wrap_ds(v["_s"][m][0])   # s = 0 na linha
        rpm = np.interp(ses.t[m], ses.rpm[0], ses.rpm[1]) if ses.rpm is not None else np.zeros(m.sum())
        return t, s, ses.x[m], ses.y[m], ses.v[m], rpm, v["_lat"][m]

    t, s, x, y, vel, rpm, n = amostrar(melhor)
    with open(os.path.join(TEL_DIR, "melhor_volta_piloto.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "s_m", "x_local_m", "y_local_m", "v_kmh", "rpm", "lateral_m"])
        for row in zip(t, s, x, y, vel, rpm, n):
            w.writerow([f"{row[0]:.3f}", f"{row[1]:.2f}", f"{row[2]:.3f}", f"{row[3]:.3f}",
                        f"{row[4] * 3.6:.2f}", f"{row[5]:.0f}", f"{row[6]:.3f}"])

    set_best = [min(v["setores_s"][j] for v in validas) for j in range(3)]
    top5 = [v["tempo_s"] for v in validas[:5]]
    ref = {
        "piloto": sessoes[0].piloto, "kart": sessoes[0].kart, "campeonato": sessoes[0].campeonato,
        "data": sessoes[0].data, "pista": tr.key, "comprimento_pista_m": round(L, 2),
        "melhor_volta_s": round(melhor["tempo_s"], 3),
        "melhor_volta_sessao": melhor["sessao"],
        "melhor_volta_mychron_s": melhor["tempo_mychron_s"],
        "media_5_melhores_s": round(float(np.mean(top5)), 3),
        "media_voltas_validas_s": round(float(np.mean([v["tempo_s"] for v in validas])), 3),
        "volta_ideal_s": round(float(sum(set_best)), 3),
        "setores_limites_m": setores + [round(L, 1)],
        "melhores_setores_s": [round(x, 3) for x in set_best],
        "setores_melhor_volta_s": [round(x, 3) for x in melhor["setores_s"]],
        "voltas_validas": len(validas),
        "voltas_total": len(todas),
        "velocidade_max_kmh": round(float(vel.max() * 3.6), 1),
        "velocidade_min_kmh": round(float(vel.min() * 3.6), 1),
    }
    with open(os.path.join(TEL_DIR, "referencia_piloto.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=1, ensure_ascii=False)
    print("[referencia]", json.dumps(ref, ensure_ascii=False))

    _figura(tr, validas, amostrar, cal, amostras, ref)


def _figura(tr, validas, amostrar, cal, amostras, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    ax = axs[0]
    for v in validas[1:6]:
        t, s, x, y, vel, rpm, n = amostrar(v)
        ax.plot(s, vel * 3.6, color="#94a3b8", lw=0.7)
    t, s, x, y, vel, rpm, n = amostrar(validas[0])
    ax.plot(s, vel * 3.6, color="#16a34a", lw=1.6, label=f"melhor volta ({validas[0]['tempo_s']:.3f} s)")
    ax.plot([], [], color="#94a3b8", label="2ª a 6ª melhores")
    for c in tr.curves:
        ax.axvspan(c["s_inicio"], c["s_fim"], color="#f1f5f9", zorder=0)
        ax.text(0.5 * (c["s_inicio"] + c["s_fim"]), 42, str(c["numero"]), ha="center", fontsize=9, color="#475569")
    for sb in ref["setores_limites_m"][1:-1]:
        ax.axvline(sb, color="#cbd5e1", ls="--", lw=0.8)
    ax.set_xlim(0, tr.length)
    ax.set_ylim(40, 115)
    ax.set_xlabel("distância desde a linha de chegada (m)")
    ax.set_ylabel("velocidade (km/h)")
    ax.set_title(f"Piloto {ref['piloto']} – velocidade × distância (curvas sombreadas)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    ax = axs[1]
    al = np.concatenate([a["alat"] for a in amostras]) / G
    ao = np.concatenate([a["alon"] for a in amostras]) / G
    ax.plot(al[::3], ao[::3], ".", ms=1, color="#2563eb", alpha=0.25)
    th = np.linspace(-np.pi / 2, np.pi / 2, 100)
    ax.plot(cal["mu_esquerda"] * np.cos(th), cal["mu_esquerda"] * np.sin(th), color="#dc2626", lw=1.2,
            label=f"μ esquerda {cal['mu_esquerda']:.2f} / direita {cal['mu_direita']:.2f}")
    ax.plot(-cal["mu_direita"] * np.cos(th), cal["mu_direita"] * np.sin(th), color="#dc2626", lw=1.2)
    ax.axhline(-cal["brake_max"] / G, color="#ea580c", ls="--", lw=1, label=f"frenagem {cal['brake_max'] / G:.2f} g")
    ax.set_aspect("equal")
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-1.2, 1.0)
    ax.set_xlabel("aceleração lateral (g)")
    ax.set_ylabel("aceleração longitudinal (g)")
    ax.set_title("Diagrama g-g das voltas válidas")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    ax = axs[2]
    vv = np.concatenate([a["v"] for a in amostras])
    ax.plot(vv[::3] * 3.6, ao[::3] * G, ".", ms=1, color="#64748b", alpha=0.2)
    pts = np.array(cal["ajuste_aceleracao"]["pontos"])
    ax.plot(pts[:, 0] * 3.6, pts[:, 1], "o", color="#2563eb", ms=4, label="percentil 95 por faixa")
    cv = np.array(cal["curva_aceleracao"])
    ax.plot(cv[:, 0] * 3.6, cv[:, 1], color="#dc2626", lw=1.5, label="modelo do simulador")
    ax.set_xlim(0, 120)
    ax.set_ylim(-1, 4)
    ax.set_xlabel("velocidade (km/h)")
    ax.set_ylabel("aceleração (m/s²)")
    ax.set_title(f"Aceleração × velocidade (v máx {cal['v_max'] * 3.6:.0f} km/h)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = os.path.join(EXPORTS, "telemetria_piloto.png")
    fig.savefig(out, dpi=120)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
