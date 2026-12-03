"""
Visualizacao do simulador com Pygame:
- Area da pista (esquerda): mapa em escala real (norte para cima) com todo o
  asfalto do kartodromo ao fundo, o tracado ativo com zebras e curvas
  numeradas, o tracado da volta atual colorido pela velocidade, a melhor volta
  da IA em linha fina e o "fantasma" do piloto real (melhor volta do MyChron)
  andando junto com a IA. A direita do mapa: painel de telemetria (HUD),
  grafico velocidade x distancia e tabela de voltas.
- Painel lateral (direita): rede neural ao vivo (DQN/PPO).
- Barra de botoes (baixo).
"""

import math

import numpy as np
import pygame

from environment import ACTIONS, LOOKAHEAD, OBS_LABELS, STEER_LEVELS, STEER_NAMES


# --- Paleta ------------------------------------------------------------------
GRASS = (87, 156, 84)
GRASS_DARK = (78, 145, 76)
SHOULDER = (150, 190, 128)
ASPHALT = (58, 62, 70)
EDGE_LINE = (245, 245, 245)
LOOK_COLOR = (250, 204, 21)
BEST_TRACE = (168, 85, 247)
PILOT_TRACE = (22, 163, 74)
TEXT = (15, 23, 42)
TEXT_MUTED = (100, 116, 139)
TEXT_LIGHT = (248, 250, 252)
PANEL = (255, 255, 255)
PANEL_BORDER = (203, 213, 225)
PANEL_DARK = (30, 41, 59)
INFO_BG = (241, 245, 249)
BTN = (37, 99, 235)
BTN_HOVER = (29, 78, 216)
BTN_DISABLED = (148, 163, 184)
BTN_TEXT = (255, 255, 255)
CARD_BG = (248, 250, 252)
CARD_BORDER = (203, 213, 225)
CARD_HOVER = (224, 231, 255)
CARD_SEL_BORDER = (37, 99, 235)
NN_BG = (15, 23, 42)
NN_TITLE = (248, 250, 252)
NN_NODE_BORDER = (148, 163, 184)
NN_LABEL = (203, 213, 225)
NN_HIGHLIGHT = (250, 204, 21)
CUR_TRACE = (37, 99, 235)


WINDOW_W, WINDOW_H = 1300, 760
TRACK_AREA_W = 1000
TRACK_AREA_H = 620
MAP_W = 540                       # largura do mapa dentro da area da pista
INFO_X = MAP_W + 8
INFO_W = TRACK_AREA_W - INFO_X - 12
RIGHT_PANEL_X = TRACK_AREA_W
RIGHT_PANEL_W = WINDOW_W - TRACK_AREA_W  # 300


_THR_SHORT = {1.0: "A", 0.0: "S", -1.0: "F"}   # acelera / solto / freia
ACTION_LABELS = [f"{STEER_NAMES[STEER_LEVELS.index(st)]} {_THR_SHORT[th]}" for st, th in ACTIONS]


def fmt_lap(t):
    if t is None:
        return "--"
    m = int(t // 60)
    return f"{m}:{t - 60 * m:06.3f}" if m else f"{t:.3f} s"


def _speed_color(v, vmax):
    """Azul (lento) -> verde -> amarelo -> vermelho (rapido)."""
    t = max(0.0, min(1.0, v / vmax))
    stops = [(0.0, (37, 99, 235)), (0.45, (34, 197, 94)), (0.75, (250, 204, 21)), (1.0, (239, 68, 68))]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0)
            return tuple(int(c0[i] + (c1[i] - c0[i]) * u) for i in range(3))
    return stops[-1][1]


# --- Button ------------------------------------------------------------------
class Button:
    def __init__(self, label, key, rect, enabled=True, color=None):
        self.label = label
        self.key = key
        self.rect = pygame.Rect(rect)
        self.enabled = enabled
        self.color = color or BTN

    def draw(self, surf, font, mouse):
        if not self.enabled:
            color = BTN_DISABLED
        else:
            color = BTN_HOVER if self.rect.collidepoint(mouse) else self.color
        pygame.draw.rect(surf, color, self.rect, border_radius=8)
        txt = font.render(self.label, True, BTN_TEXT)
        surf.blit(txt, txt.get_rect(center=self.rect.center))

    def handle(self, pos):
        if self.enabled and self.rect.collidepoint(pos):
            return self.key
        return None


# --- Desenho do kart ---------------------------------------------------------
KART_ESCALA_VISUAL = 4.0   # o kart e desenhado 4x maior que a escala da pista para ficar visivel


def draw_car(surface, vehicle, x, y, heading, px_por_m):
    """Kart visto de cima com as proporcoes reais (comprimento, largura e
    entre-eixos de vehicles.DIMENSOES). `heading` em coordenadas de tela (y para
    baixo); `px_por_m` ja inclui o aumento visual."""
    comp = vehicle["comprimento_m"]
    larg = vehicle["largura_m"]
    eixos = vehicle["entre_eixos_m"]
    cos_h, sin_h = math.cos(heading), math.sin(heading)

    def rot(lx, ly):   # (m ao longo do kart, m para o lado) -> pixel
        return (x + (lx * cos_h - ly * sin_h) * px_por_m, y + (lx * sin_h + ly * cos_h) * px_por_m)

    # pneus (traseiros mais largos), nas pontas do entre-eixos e da largura
    for ex, pc, pl in ((eixos / 2, 0.26, 0.14), (-eixos / 2, 0.28, 0.20)):
        for lado in (1, -1):
            cy = lado * (larg / 2 - pl / 2)
            pneu = [rot(ex + dx, cy + dy) for dx, dy in
                    ((pc / 2, pl / 2), (pc / 2, -pl / 2), (-pc / 2, -pl / 2), (-pc / 2, pl / 2))]
            pygame.draw.polygon(surface, vehicle["wheel_color"], pneu)
    # chassi: bico, laterais entre os eixos e para-choque traseiro
    meia = [(comp / 2, 0.30), (eixos / 2 + 0.05, 0.42), (eixos / 2 - 0.15, larg / 2 - 0.24),
            (-eixos / 2 + 0.17, larg / 2 - 0.24), (-eixos / 2 - 0.10, 0.45), (-comp / 2, 0.55)]
    corpo = meia + [(px_, -py_) for px_, py_ in reversed(meia)]
    pontos = [rot(*p) for p in corpo]
    pygame.draw.polygon(surface, vehicle["color"], pontos)
    pygame.draw.polygon(surface, (30, 30, 30), pontos, 1)
    # capacete do piloto
    cx, cy = rot(-0.15, 0.0)
    pygame.draw.circle(surface, vehicle["accent"], (int(cx), int(cy)), max(2, int(0.15 * px_por_m)))


def _activation_color(v, vmax=1.0):
    """v -> RGB. negativo=azul, zero=cinza escuro, positivo=vermelho/amarelo."""
    if vmax <= 0:
        vmax = 1.0
    t = max(-1.0, min(1.0, v / vmax))
    if t >= 0:
        return (int(40 + t * 215), int(60 + t * 130), int(60 + t * 20))
    return (int(50 + abs(t) * 20), int(60 + abs(t) * 130), int(80 + abs(t) * 175))



# --- Asfalto do kartodromo (projeto executivo) -------------------------------
_KARTODROMO = {}
KARTODROMO_ASPHALT = (104, 108, 116)


def _kartodromo_surface():
    """Superficie RGBA com o asfalto de todo o kartodromo e os metadados do
    georreferenciamento. Fica em cache (carrega uma vez)."""
    if "surf" in _KARTODROMO:
        return _KARTODROMO["surf"]
    import json
    import os
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kartodromo")
    meta_path = os.path.join(base, "kartodromo.json")
    if not os.path.exists(meta_path):
        _KARTODROMO["surf"] = None
        return None
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)["mascara"]
    from PIL import Image
    mask = np.array(Image.open(os.path.join(base, meta["arquivo"])).convert("L")) > 127
    rgba = np.zeros(mask.shape + (4,), dtype=np.uint8)
    rgba[mask] = KARTODROMO_ASPHALT + (255,)
    surf = pygame.image.frombuffer(rgba.tobytes(), (mask.shape[1], mask.shape[0]), "RGBA").convert_alpha()
    _KARTODROMO["surf"] = (surf, meta)
    return _KARTODROMO["surf"]

# --- Transformacao mundo (m) -> tela (px) -------------------------------------
class WorldView:
    def __init__(self, bbox, rect, pad=26):
        xmin, ymin, xmax, ymax = bbox
        self.scale = min((rect.w - 2 * pad) / (xmax - xmin), (rect.h - 2 * pad) / (ymax - ymin))
        self.ox = rect.x + (rect.w - (xmax - xmin) * self.scale) / 2 - xmin * self.scale
        self.oy = rect.y + (rect.h - (ymax - ymin) * self.scale) / 2 + ymax * self.scale

    def pt(self, x, y):
        return (self.ox + x * self.scale, self.oy - y * self.scale)

    def pts(self, arr):
        a = np.asarray(arr, dtype=np.float64)
        return [(float(self.ox + x * self.scale), float(self.oy - y * self.scale)) for x, y in a]


# --- Renderer principal ------------------------------------------------------
class Renderer:
    def __init__(self, env, title="Prototipo TCC", pilot=None):
        """`pilot`: referencia do piloto, dict com 'lap_s' e opcionalmente
        'trace' [(dist, x, y, v), ...] e 'name'."""
        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 16)
        self.font_small = pygame.font.SysFont("Arial", 13)
        self.font_tiny = pygame.font.SysFont("Arial", 11)
        self.font_big = pygame.font.SysFont("Arial", 20, bold=True)
        self.font_bold = pygame.font.SysFont("Arial", 16, bold=True)
        self.pilot = pilot
        self.buttons = self._build_buttons()
        self.set_env(env)

    def set_env(self, env):
        self.env = env
        # topo reservado para o titulo do mapa
        self.view = WorldView(env.track.bbox, pygame.Rect(0, 40, MAP_W, TRACK_AREA_H - 40), pad=22)
        self._track_cache = None

    def _build_buttons(self):
        y = TRACK_AREA_H + 20
        defs = [
            ("Iniciar/Continuar", "start", 150),
            ("Vel: 1x", "speed", 100),
            ("Encerrar episodio", "stop", 150),
            ("Salvar modelo", "save", 140),
            ("Exportar graficos", "export", 160),
            ("Reconfigurar", "back", 130),
        ]
        out = []
        x = 20
        for label, key, w in defs:
            color = (15, 118, 110) if key == "speed" else None
            out.append(Button(label, key, (x, y, w, 42), color=color))
            x += w + 6
        out.append(Button("Sair", "quit", (WINDOW_W - 90, y, 70, 42), color=(220, 38, 38)))
        return out

    def set_speed_label(self, mult):
        for b in self.buttons:
            if b.key == "speed":
                b.label = f"Vel: {int(mult)}x" if mult == int(mult) else f"Vel: {mult}x"
                break

    def get_buttons(self):
        return self.buttons

    def draw_frame(self, info_lines, status_text, mouse_pos, side_panel=None):
        self._draw_track_background()
        self._draw_traces()
        self._draw_car()
        self._draw_hud(info_lines, status_text)
        self._draw_speed_chart()
        self._draw_lap_table()
        self._draw_right_panel(side_panel)
        self._draw_panel(mouse_pos)
        pygame.display.flip()

    def tick(self, fps):
        self.clock.tick(fps)

    def poll_events(self):
        return list(pygame.event.get())

    def quit(self):
        pass

    # -- pista (estatica, em cache) -------------------------------------------
    def _draw_track_background(self):
        if self._track_cache is None:
            self._track_cache = self._build_track_surface()
        self.screen.blit(self._track_cache, (0, 0))

    def _build_track_surface(self):
        surf = pygame.Surface((TRACK_AREA_W, TRACK_AREA_H))
        surf.fill(INFO_BG)
        map_rect = pygame.Rect(0, 0, MAP_W, TRACK_AREA_H)
        mapa = surf.subsurface(map_rect)   # recorta tudo que passar do mapa
        mapa.fill(GRASS)
        # grama cortada em faixas diagonais, como nos kartodromos
        for k in range(-TRACK_AREA_H, MAP_W, 28):
            pygame.draw.polygon(mapa, GRASS_DARK, [(k, 0), (k + 14, 0), (k + 14 + TRACK_AREA_H, TRACK_AREA_H),
                                                   (k + TRACK_AREA_H, TRACK_AREA_H)])

        tr = self.env.track
        v = self.view
        # 1) complexo inteiro do kartodromo: todos os ramais, box e paddock (projeto executivo)
        self._draw_kartodromo(mapa)

        # 2) tracado ativo: acostamento, asfalto, zebras e linhas brancas
        ls, rs = v.pts(tr.left_shoulder), v.pts(tr.right_shoulder)
        le, re = v.pts(tr.left_edge), v.pts(tr.right_edge)
        n = tr.n
        for i in range(n):
            j = (i + 1) % n
            pygame.draw.polygon(mapa, SHOULDER, [ls[i], ls[j], rs[j], rs[i]])
        for i in range(n):
            j = (i + 1) % n
            pygame.draw.polygon(mapa, ASPHALT, [le[i], le[j], re[j], re[i]])
        self._draw_kerbs(mapa)
        pygame.draw.lines(mapa, EDGE_LINE, True, le, 1)
        pygame.draw.lines(mapa, EDGE_LINE, True, re, 1)
        self._draw_grid_and_line(mapa)
        self._draw_direction_arrows(mapa)

        # numeros das curvas, do lado de fora de cada curva
        for c in tr.curves:
            s_mid = 0.5 * (c["s_inicio"] + c["s_fim"])
            i = int(np.searchsorted(tr.s, s_mid)) % n
            side = 1.0 if c["sentido"] == "direita" else -1.0
            off = tr.half_w[i] + 8.0
            wx = tr.pts[i][0] + tr.normal[i][0] * off * side
            wy = tr.pts[i][1] + tr.normal[i][1] * off * side
            px, py = v.pt(wx, wy)
            pygame.draw.circle(mapa, (255, 255, 255), (int(px), int(py)), 8)
            pygame.draw.circle(mapa, PANEL_DARK, (int(px), int(py)), 8, 1)
            t = self.font_tiny.render(str(c["numero"]), True, TEXT)
            mapa.blit(t, t.get_rect(center=(int(px), int(py))))

        # escala, norte e titulo
        bar_m = 50
        x0, y0 = 16, TRACK_AREA_H - 22
        pygame.draw.line(mapa, TEXT_LIGHT, (x0, y0), (x0 + bar_m * v.scale, y0), 3)
        mapa.blit(self.font_tiny.render(f"{bar_m} m", True, TEXT_LIGHT), (x0, y0 - 16))
        ax, ay = MAP_W - 26, TRACK_AREA_H - 44
        pygame.draw.polygon(mapa, TEXT_LIGHT, [(ax, ay - 12), (ax - 6, ay + 6), (ax + 6, ay + 6)])
        mapa.blit(self.font_tiny.render("N", True, TEXT_LIGHT), (ax - 4, ay + 8))
        head = pygame.Surface((MAP_W - 16, 40), pygame.SRCALPHA)
        head.fill((15, 23, 42, 150))
        mapa.blit(head, (8, 6))
        mapa.blit(self.font_small.render(tr.name, True, TEXT_LIGHT), (14, 9))
        sentido = getattr(tr, "sentido", "horário")
        mapa.blit(self.font_tiny.render(f"{tr.length:.1f} m  |  {len(tr.curves)} curvas  |  sentido {sentido}"
                                        f"  |  cinza claro: demais ramais do kartódromo",
                                        True, TEXT_LIGHT), (14, 27))
        return surf

    def _draw_kartodromo(self, mapa):
        """Asfalto de todo o kartodromo (data/kartodromo/asfalto.png, extraido
        do PDF do projeto executivo), em cinza mais claro que o tracado ativo."""
        try:
            img = _kartodromo_surface()
        except Exception:
            return
        if img is None:
            return
        surf, meta = img
        v = self.view
        x0, ytop = meta["x0"], meta["y_topo"]
        w_m = meta["largura_px"] * meta["res_m"]
        h_m = meta["altura_px"] * meta["res_m"]
        px, py = v.pt(x0, ytop)
        size = (max(1, int(round(w_m * v.scale))), max(1, int(round(h_m * v.scale))))
        mapa.blit(pygame.transform.smoothscale(surf, size), (int(round(px)), int(round(py))))

    def _draw_kerbs(self, mapa):
        """Zebras vermelho/brancas: por dentro no apice (metade central da
        curva) e por fora na saida (ultimo terco da curva e 8 m apos)."""
        tr = self.env.track
        v = self.view
        largura = 1.0      # m
        passo = 1.5        # m por bloco de cor
        for c in tr.curves:
            ini, fim = c["s_inicio"], c["s_fim"]
            if fim < ini:
                fim += tr.length
            comp = fim - ini
            lado_dentro = 1.0 if c["sentido"] == "esquerda" else -1.0
            trechos = [(ini + 0.25 * comp, fim - 0.25 * comp, lado_dentro),
                       (fim - 0.35 * comp, fim + 8.0, -lado_dentro)]
            for a, b, lado in trechos:
                ss = np.arange(a, b, passo)
                for k, s0 in enumerate(ss):
                    quad = []
                    for sv, extra in ((s0, 0.0), (min(s0 + passo, b), 0.0), (min(s0 + passo, b), largura),
                                      (s0, largura)):
                        p = tr.pos_at(sv)
                        i = int(np.searchsorted(tr.s, sv % tr.length)) % tr.n
                        nx, ny = tr.normal[i]
                        hw = float(tr.half_width_at(sv))
                        d = lado * (hw + extra)
                        quad.append(v.pt(float(p[0] + nx * d), float(p[1] + ny * d)))
                    cor = (220, 38, 38) if k % 2 == 0 else (250, 250, 250)
                    pygame.draw.polygon(mapa, cor, quad)

    def _draw_grid_and_line(self, mapa):
        """Linha de chegada quadriculada em s = 0 e as marcas do grid de largada."""
        tr = self.env.track
        v = self.view
        i0 = 0
        tx, ty = math.cos(tr.tangent[i0]), math.sin(tr.tangent[i0])
        nx, ny = tr.normal[i0]
        hw = tr.half_w[i0]
        cols, rows, depth = 10, 2, 1.0
        cw = 2 * hw / cols
        for r in range(rows):
            for c in range(cols):
                off_n = -hw + c * cw
                off_t = (r - rows / 2) * depth
                corners = []
                for dn, dt in [(0, 0), (cw, 0), (cw, depth), (0, depth)]:
                    wx = tr.pts[i0][0] + nx * (off_n + dn) + tx * (off_t + dt)
                    wy = tr.pts[i0][1] + ny * (off_n + dn) + ty * (off_t + dt)
                    corners.append(v.pt(wx, wy))
                color = (250, 250, 250) if (r + c) % 2 == 0 else (20, 20, 20)
                pygame.draw.polygon(mapa, color, corners)
        # grid: posicoes em zigue-zague a cada 6 m antes da linha
        for k in range(6):
            s0 = tr.length - 2.0 - 6.0 * k
            p = tr.pos_at(s0)
            i = int(np.searchsorted(tr.s, s0)) % tr.n
            nx, ny = tr.normal[i]
            lado = 1.0 if k % 2 == 0 else -1.0
            hw = float(tr.half_width_at(s0))
            a = (p[0] + nx * lado * hw * 0.15, p[1] + ny * lado * hw * 0.15)
            b = (p[0] + nx * lado * hw * 0.75, p[1] + ny * lado * hw * 0.75)
            pygame.draw.line(mapa, (235, 235, 235), v.pt(*a), v.pt(*b), 1)

    def _draw_direction_arrows(self, mapa):
        """Setas brancas discretas indicando o sentido de corrida."""
        tr = self.env.track
        v = self.view
        retas = np.abs(tr.kappa) < 0.004
        for frac in (0.06, 0.55, 0.92):
            s0 = frac * tr.length
            i = int(np.searchsorted(tr.s, s0)) % tr.n
            # procura um ponto de reta perto
            for d in range(0, 60):
                j = (i + d) % tr.n
                if retas[j]:
                    i = j
                    break
            p = tr.pts[i]
            ang = tr.tangent[i]
            tx, ty = math.cos(ang), math.sin(ang)
            nx, ny = tr.normal[i]
            pts = [(p[0] + tx * 3.0, p[1] + ty * 3.0), (p[0] - tx * 1.5 + nx * 1.8, p[1] - ty * 1.5 + ny * 1.8),
                   (p[0] - tx * 0.6, p[1] - ty * 0.6), (p[0] - tx * 1.5 - nx * 1.8, p[1] - ty * 1.5 - ny * 1.8)]
            pygame.draw.polygon(mapa, (226, 232, 240), [v.pt(*q) for q in pts])

    # -- elementos dinamicos --------------------------------------------------
    def _draw_traces(self):
        env = self.env
        v = self.view
        surf = self.screen
        if self.pilot and self.pilot.get("trace"):
            pts = v.pts([(p[1], p[2]) for p in self.pilot["trace"]])
            if len(pts) > 1:
                pygame.draw.lines(surf, PILOT_TRACE, False, pts, 1)
        if env.best_lap_trace:
            pts = v.pts([(p[1], p[2]) for p in env.best_lap_trace])
            if len(pts) > 1:
                pygame.draw.lines(surf, BEST_TRACE, False, pts, 1)
        trace = env.lap_trace
        if len(trace) > 1:
            prev = v.pt(trace[0][1], trace[0][2])
            for k in range(1, len(trace)):
                p = trace[k]
                cur = v.pt(p[1], p[2])
                pygame.draw.line(surf, _speed_color(p[3], env.MAX_SPEED), prev, cur, 3)
                prev = cur
        # pontos de lookahead (o que a rede "ve" da pista a frente)
        for p in env.track.pos_at(env.s_on + LOOKAHEAD):
            sx, sy = v.pt(p[0], p[1])
            pygame.draw.circle(surf, LOOK_COLOR, (int(sx), int(sy)), 2)

    def _draw_car(self):
        env = self.env
        self._draw_pilot_ghost()
        sx, sy = self.view.pt(env.x, env.y)
        draw_car(self.screen, env.vehicle, sx, sy, -env.heading, self.view.scale * KART_ESCALA_VISUAL)

    def _pilot_ghost_state(self):
        """Onde o piloto estava no mesmo instante da volta da IA, e o delta de
        tempo no ponto em que a IA esta agora (+ = IA atras)."""
        p = self.pilot
        env = self.env
        # so nas voltas lancadas: a do piloto tambem e lancada
        if not p or "t" not in p or not env.lap_timing or not env.lap_flying:
            return None
        t = env.lap_time_s
        if t > p["t"][-1]:
            return None
        x = float(np.interp(t, p["t"], p["x"]))
        y = float(np.interp(t, p["t"], p["y"]))
        k = int(np.searchsorted(p["t"], t))
        k0, k1 = max(0, k - 2), min(len(p["t"]) - 1, k + 2)
        hd = math.atan2(p["y"][k1] - p["y"][k0], p["x"][k1] - p["x"][k0])
        delta = None
        if 0.0 < env.lap_dist < p["s"][-1]:
            delta = env.lap_time_s - float(np.interp(env.lap_dist, p["s"], p["t"]))
        return x, y, hd, delta

    def _draw_pilot_ghost(self):
        st = self._pilot_ghost_state()
        if st is None:
            return
        x, y, hd, _ = st
        sx, sy = self.view.pt(x, y)
        ghost = dict(self.env.vehicle, color=PILOT_TRACE, accent=(220, 252, 231))
        pygame.draw.circle(self.screen, PILOT_TRACE, (int(sx), int(sy)), 11, 1)
        draw_car(self.screen, ghost, sx, sy, -hd, self.view.scale * KART_ESCALA_VISUAL)
        t = self.font_tiny.render(self.pilot.get("name", "Piloto"), True, (255, 255, 255))
        bg = pygame.Rect(0, 0, t.get_width() + 6, t.get_height() + 2)
        bg.midbottom = (int(sx), int(sy) - 12)
        pygame.draw.rect(self.screen, PILOT_TRACE, bg, border_radius=3)
        self.screen.blit(t, (bg.x + 3, bg.y + 1))

    def _draw_hud(self, lines, status_text):
        x, y, w = INFO_X, 10, INFO_W
        h = 44 + 21 * len(lines)
        box = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, PANEL, box, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, box, 1, border_radius=8)
        self.screen.blit(self.font_bold.render("Telemetria da IA", True, TEXT), (x + 12, y + 10))
        if status_text:
            t = self.font_small.render(status_text, True, TEXT_LIGHT)
            bg = pygame.Rect(x + w - t.get_width() - 32, y + 8, t.get_width() + 20, t.get_height() + 6)
            pygame.draw.rect(self.screen, PANEL_DARK, bg, border_radius=6)
            self.screen.blit(t, (bg.x + 10, bg.y + 3))
        yy = y + 38
        for line in lines:
            self.screen.blit(self.font.render(line, True, TEXT), (x + 12, yy))
            yy += 21
        self._hud_bottom = y + h

    def _draw_speed_chart(self):
        env = self.env
        L = env.track.length
        top = getattr(self, "_hud_bottom", 220) + 10
        rect = pygame.Rect(INFO_X, top, INFO_W, 200)
        pygame.draw.rect(self.screen, PANEL, rect, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, rect, 1, border_radius=8)
        self.screen.blit(self.font_small.render("Velocidade x distância na volta (km/h)", True, TEXT),
                         (rect.x + 12, rect.y + 8))
        plot = pygame.Rect(rect.x + 36, rect.y + 30, rect.w - 50, rect.h - 64)
        vmax_kmh = math.ceil(env.MAX_SPEED * 3.6 / 10) * 10

        def to_px(d, vel):
            return (plot.x + plot.w * max(0.0, min(1.0, d / L)),
                    plot.bottom - plot.h * min(1.0, vel * 3.6 / vmax_kmh))

        for kmh in range(0, vmax_kmh + 1, 30):
            yy = plot.bottom - plot.h * kmh / vmax_kmh
            pygame.draw.line(self.screen, (226, 232, 240), (plot.x, yy), (plot.right, yy), 1)
            t = self.font_tiny.render(str(kmh), True, TEXT_MUTED)
            self.screen.blit(t, t.get_rect(midright=(plot.x - 4, yy)))
        last_x, row = -99.0, 0
        for c in env.track.curves:
            cx = plot.x + plot.w * (0.5 * (c["s_inicio"] + c["s_fim"])) / L
            pygame.draw.line(self.screen, (241, 245, 249), (cx, plot.y), (cx, plot.bottom), 1)
            row = (1 - row) if cx - last_x < 14 else 0   # alterna altura se colar no vizinho
            last_x = cx
            t = self.font_tiny.render(str(c["numero"]), True, TEXT_MUTED)
            self.screen.blit(t, t.get_rect(midtop=(cx, plot.bottom + 2 + 9 * row)))
        pygame.draw.rect(self.screen, PANEL_BORDER, plot, 1)

        def draw_series(trace, color, width):
            if not trace or len(trace) < 2:
                return
            step = max(1, len(trace) // 400)
            pts = [to_px(p[0], p[3]) for p in trace[::step]]
            pygame.draw.lines(self.screen, color, False, pts, width)

        if self.pilot:
            draw_series(self.pilot.get("trace"), PILOT_TRACE, 2)
        draw_series(env.best_lap_trace, BEST_TRACE, 2)
        draw_series(env.lap_trace, CUR_TRACE, 2)

        lx = rect.x + 12
        ly = rect.bottom - 16
        for label, color in [("volta atual", CUR_TRACE), ("melhor volta IA", BEST_TRACE)] + (
                [("piloto", PILOT_TRACE)] if self.pilot and self.pilot.get("trace") else []):
            pygame.draw.line(self.screen, color, (lx, ly + 6), (lx + 14, ly + 6), 3)
            t = self.font_tiny.render(label, True, TEXT)
            self.screen.blit(t, (lx + 18, ly))
            lx += t.get_width() + 34
        t = self.font_tiny.render("curvas", True, TEXT_MUTED)
        self.screen.blit(t, (rect.right - t.get_width() - 10, rect.bottom - 16))
        self._chart_bottom = rect.bottom

    def _draw_lap_table(self):
        env = self.env
        top = getattr(self, "_chart_bottom", 430) + 10
        rect = pygame.Rect(INFO_X, top, INFO_W, TRACK_AREA_H - top - 10)
        if rect.h < 60:
            return
        pygame.draw.rect(self.screen, PANEL, rect, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, rect, 1, border_radius=8)
        pilot_s = self.pilot.get("lap_s") if self.pilot else None

        col1 = rect.x + 12
        col2 = rect.x + rect.w // 2 + 6
        self.screen.blit(self.font_small.render("Melhor volta IA", True, TEXT_MUTED), (col1, rect.y + 8))
        self.screen.blit(self.font_big.render(fmt_lap(env.best_lap_s), True, BEST_TRACE), (col1, rect.y + 24))
        self.screen.blit(self.font_small.render("Melhor volta do piloto", True, TEXT_MUTED), (col2, rect.y + 8))
        self.screen.blit(self.font_big.render(fmt_lap(pilot_s) if pilot_s else "sem telemetria aqui",
                                              True, PILOT_TRACE), (col2, rect.y + 24))
        if pilot_s and env.best_lap_s:
            d = env.best_lap_s - pilot_s
            color = (22, 163, 74) if d < 0 else (220, 38, 38)
            msg = f"IA {'mais rápida' if d < 0 else 'mais lenta'} que o piloto: {d:+.3f} s"
            self.screen.blit(self.font_bold.render(msg, True, color), (col1, rect.y + 52))

        y = rect.y + 76
        st = self._pilot_ghost_state()
        if st is not None and st[3] is not None:
            d = st[3]
            cor = (22, 163, 74) if d < 0 else (220, 38, 38)
            txt = f"Delta ao vivo x {self.pilot.get('name', 'piloto')}: {d:+.2f} s " + \
                  ("(IA à frente)" if d < 0 else "(IA atrás)")
            self.screen.blit(self.font_small.render(txt, True, cor), (col1, y))
            y += 20
        elif self.pilot and self.pilot.get("ideal_s"):
            txt = (f"Piloto: média 5 melhores {fmt_lap(self.pilot['media5_s'])}  |  "
                   f"volta ideal {fmt_lap(self.pilot['ideal_s'])}")
            self.screen.blit(self.font_small.render(txt, True, TEXT_MUTED), (col1, y))
            y += 20
        laps = env.lap_history[-4:]
        start_no = len(env.lap_history) - len(laps) + 1
        for k, (t, flying) in enumerate(laps):
            txt = f"Volta {start_no + k}: {fmt_lap(t)}" + ("" if flying else "  (largada parada)")
            if y + 16 > rect.bottom:
                break
            self.screen.blit(self.font_small.render(txt, True, TEXT), (col1, y))
            y += 17

    def _draw_right_panel(self, side_panel):
        rect = pygame.Rect(RIGHT_PANEL_X, 0, RIGHT_PANEL_W, TRACK_AREA_H)
        if side_panel is None:
            pygame.draw.rect(self.screen, INFO_BG, rect)
            return
        side_panel(self.screen, rect, self.font, self.font_small, self.font_tiny, self.font_big)

    def _draw_panel(self, mouse_pos):
        rect = pygame.Rect(0, TRACK_AREA_H, WINDOW_W, WINDOW_H - TRACK_AREA_H)
        pygame.draw.rect(self.screen, PANEL, rect)
        pygame.draw.line(self.screen, PANEL_BORDER, (0, TRACK_AREA_H), (WINDOW_W, TRACK_AREA_H), 1)
        for b in self.buttons:
            b.draw(self.screen, self.font, mouse_pos)
        hint = "Atalhos: [+/-] velocidade  [S] salvar  [E] exportar  [R] reset  [B] reconfigurar  [Esc] sair"
        self.screen.blit(self.font_small.render(hint, True, TEXT), (20, WINDOW_H - 22))


# --- Telas de selecao --------------------------------------------------------
def _picker_screen(title, subtitle, items, draw_preview=None):
    pygame.init()
    pygame.display.set_caption("Prototipo TCC - " + title)
    W, H = 760, 560
    screen = pygame.display.set_mode((W, H))
    clock = pygame.time.Clock()
    font_big = pygame.font.SysFont("Arial", 24, bold=True)
    font = pygame.font.SysFont("Arial", 18, bold=True)
    font_small = pygame.font.SysFont("Arial", 14)

    card_w = 340
    card_h = 105
    gap = 20
    rows = math.ceil(len(items) / 2)
    total_h = rows * card_h + (rows - 1) * gap
    start_y = 110
    cards = []
    for idx, (key, name, desc) in enumerate(items):
        r = idx // 2
        c = idx % 2
        x = (W - 2 * card_w - gap) // 2 + c * (card_w + gap)
        y = start_y + r * (card_h + gap)
        cards.append((key, name, desc, pygame.Rect(x, y, card_w, card_h)))

    confirm = Button("Confirmar", "ok", (W // 2 - 80, start_y + total_h + 30, 160, 44))
    cancel_btn = Button("Cancelar", "cancel", (20, start_y + total_h + 30, 110, 44), color=(100, 116, 139))

    selected = items[0][0]
    while True:
        mouse = pygame.mouse.get_pos()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return None
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                return None
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_RETURN, pygame.K_SPACE):
                return selected
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                for key, _, _, r in cards:
                    if r.collidepoint(ev.pos):
                        selected = key
                if confirm.handle(ev.pos):
                    return selected
                if cancel_btn.handle(ev.pos):
                    return None

        screen.fill(INFO_BG)
        t = font_big.render(title, True, TEXT)
        screen.blit(t, t.get_rect(center=(W // 2, 40)))
        if subtitle:
            s = font_small.render(subtitle, True, TEXT)
            screen.blit(s, s.get_rect(center=(W // 2, 76)))

        for key, name, desc, r in cards:
            hover = r.collidepoint(mouse)
            sel = key == selected
            bg = CARD_HOVER if (hover or sel) else CARD_BG
            border = CARD_SEL_BORDER if sel else CARD_BORDER
            pygame.draw.rect(screen, bg, r, border_radius=10)
            pygame.draw.rect(screen, border, r, 2 if sel else 1, border_radius=10)
            screen.blit(font.render(name, True, TEXT), (r.x + 16, r.y + 12))
            for i, ln in enumerate(_wrap(desc, 28 if draw_preview else 36)[:3]):
                screen.blit(font_small.render(ln, True, TEXT), (r.x + 16, r.y + 40 + i * 18))
            if draw_preview is not None:
                draw_preview(screen, key, pygame.Rect(r.right - 90, r.y + 18, 70, 70))

        confirm.draw(screen, font, mouse)
        cancel_btn.draw(screen, font, mouse)
        pygame.display.flip()
        clock.tick(60)


def _wrap(s, max_chars):
    words = s.split()
    out = []
    line = ""
    for w in words:
        if len(line) + len(w) + 1 > max_chars:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        out.append(line)
    return out


def show_algo_picker():
    items = [
        ("ppo", "PPO (recomendado)",
         "Rede neural, 3 camadas ocultas, ações contínuas. Modelo para bater o piloto."),
        ("dqn", "DQN",
         "Rede neural, 3 camadas ocultas, 21 ações discretas (7 de esterço x 3 de pedal)."),
    ]

    def preview(surf, key, rect):
        pygame.draw.rect(surf, (228, 232, 240), rect, border_radius=8)
        # entrada, 3 camadas ocultas e saida (PPO e DQN tem 3 ocultas)
        xs = [rect.x + 9, rect.x + 22, rect.x + 35, rect.x + 48, rect.x + 61]
        ocultas = [rect.y + 20, rect.y + 35, rect.y + 50]
        ys_layers = [
            [rect.y + 15, rect.y + 35, rect.y + 55],
            ocultas, ocultas, ocultas,
            [rect.y + 25, rect.y + 45] if key == "ppo" else [rect.y + 18, rect.y + 35, rect.y + 52],
        ]
        for i in range(len(xs) - 1):
            for y1 in ys_layers[i]:
                for y2 in ys_layers[i + 1]:
                    pygame.draw.line(surf, (148, 163, 184), (xs[i], y1), (xs[i + 1], y2), 1)
        colors = [(34, 197, 94), (37, 99, 235), (37, 99, 235), (37, 99, 235), (220, 38, 38)]
        for i, ys in enumerate(ys_layers):
            for y in ys:
                pygame.draw.circle(surf, colors[i], (xs[i], y), 4)

    return _picker_screen("Selecione o algoritmo", "As duas são redes neurais com 3 camadas ocultas.", items, preview)


# --- Paineis laterais --------------------------------------------------------
def draw_nn_panel(surface, rect, font, font_small, font_tiny, font_big,
                  algo="ppo", activations=None, training=False, timesteps=(0, 0), arch=None):
    """Painel lateral com a rede neural (DQN ou ator do PPO) ao vivo. Desenha
    quantas camadas ocultas a rede tiver (cada coluna mostra 10 neuronios
    amostrados ao longo da camada)."""
    pygame.draw.rect(surface, NN_BG, rect)
    pygame.draw.rect(surface, (51, 65, 85), rect, 1)

    if activations and activations.get("hidden"):
        hidden = [np.asarray(h).flatten() for h in activations["hidden"]]
        sizes = [h.size for h in hidden]
    else:
        hidden = None
        sizes = list(arch) if arch else ([64, 64, 64] if algo == "ppo" else [128, 128, 128])
    n_hid = len(sizes)

    title = "Rede Neural PPO (ator)" if algo == "ppo" else "Rede Neural DQN"
    surface.blit(font_big.render(title, True, NN_TITLE), (rect.x + 16, rect.y + 14))
    badge_text = "TREINANDO" if training else "EXECUTANDO"
    badge_color = (37, 99, 235) if training else (34, 197, 94)
    bt = font_tiny.render(badge_text, True, NN_TITLE)
    bbg = pygame.Rect(rect.x + 16, rect.y + 44, bt.get_width() + 12, bt.get_height() + 4)
    pygame.draw.rect(surface, badge_color, bbg, border_radius=4)
    surface.blit(bt, (bbg.x + 6, bbg.y + 2))
    arq = font_tiny.render(f"{n_hid} camadas ocultas: " + " · ".join(str(n) for n in sizes), True, NN_LABEL)
    surface.blit(arq, (bbg.right + 8, bbg.y + 2))

    n_out = 2 if algo == "ppo" else len(ACTIONS)
    out_labels = ["esterço", "acel/freio"] if algo == "ppo" else ACTION_LABELS

    pad_top = 90
    pad_bot = 64
    avail_h = rect.h - pad_top - pad_bot
    x_in, x_out = rect.x + 70, rect.x + 228
    col_xs = [int(x_in + (x_out - x_in) * i / (n_hid + 1)) for i in range(n_hid + 2)]
    n_show = 10 if n_hid <= 2 else 9
    n_per_layer = [len(OBS_LABELS)] + [n_show] * n_hid + [n_out]
    layer_ys = []
    for n in n_per_layer:
        spacing = avail_h / max(n, 1)
        layer_ys.append([int(rect.y + pad_top + spacing / 2 + i * spacing) for i in range(n)])

    conn_color = (30, 41, 59) if activations is None else (37, 65, 110)
    for li in range(len(col_xs) - 1):
        for y1 in layer_ys[li]:
            for y2 in layer_ys[li + 1]:
                pygame.draw.line(surface, conn_color, (col_xs[li] + 5, y1), (col_xs[li + 1] - 5, y2), 1)

    heads = ["Entrada"] + [f"Oc. {i + 1}" for i in range(n_hid)] + ["Saída"]
    for i, h in enumerate(heads):
        t = font_tiny.render(h, True, NN_LABEL)
        surface.blit(t, t.get_rect(midtop=(col_xs[i], rect.y + pad_top - 18)))

    in_vals = activations["input"] if activations else np.zeros(len(OBS_LABELS))
    for i, y in enumerate(layer_ys[0]):
        v = float(in_vals[i]) if i < len(in_vals) else 0.0
        pygame.draw.circle(surface, _activation_color(v, 1.0), (col_xs[0], y), 6)
        pygame.draw.circle(surface, NN_NODE_BORDER, (col_xs[0], y), 6, 1)
        lbl = font_tiny.render(OBS_LABELS[i], True, NN_LABEL)
        surface.blit(lbl, lbl.get_rect(midright=(col_xs[0] - 10, y)))

    r_hid = 6 if n_hid <= 2 else 5
    for hl in range(1, n_hid + 1):
        if hidden is not None:
            vals = hidden[hl - 1]
            # amostra neuronios espalhados pela camada inteira
            pick = np.linspace(0, vals.size - 1, n_per_layer[hl]).astype(int)
            vals = vals[pick]
            vmax = float(np.max(np.abs(vals))) or 1.0
        else:
            vals = np.zeros(n_per_layer[hl])
            vmax = 1.0
        for i, y in enumerate(layer_ys[hl]):
            pygame.draw.circle(surface, _activation_color(float(vals[i]), vmax), (col_xs[hl], y), r_hid)
            pygame.draw.circle(surface, NN_NODE_BORDER, (col_xs[hl], y), r_hid, 1)

    if activations:
        out_vals = np.asarray(activations["output"]).flatten()
    else:
        out_vals = np.zeros(n_out)
    if algo == "ppo":
        out_vals = np.clip(out_vals, -1.0, 1.0)
        max_idx = -1
        vmax = 1.0
    else:
        max_idx = int(np.argmax(out_vals)) if activations else -1
        vmax = float(np.max(np.abs(out_vals))) or 1.0
    r_out = 9 if n_out <= 4 else 6
    xo = col_xs[-1]
    for i, y in enumerate(layer_ys[-1]):
        if i == max_idx:
            pygame.draw.circle(surface, NN_HIGHLIGHT, (xo, y), r_out + 3)
        pygame.draw.circle(surface, _activation_color(float(out_vals[i]), vmax), (xo, y), r_out)
        pygame.draw.circle(surface, NN_NODE_BORDER, (xo, y), r_out, 1)
        lbl_color = NN_HIGHLIGHT if i == max_idx else NN_LABEL
        tx = xo + r_out + 4
        if algo == "ppo":
            surface.blit(font_tiny.render(out_labels[i], True, lbl_color), (tx, y - 14))
            surface.blit(font_small.render(f"{out_vals[i]:+.2f}", True, NN_TITLE), (tx, y))
        else:
            surface.blit(font_tiny.render(out_labels[i], True, lbl_color), (tx, y - 7))

    done, total = timesteps
    px, py = rect.x + 16, rect.y + rect.h - 52
    pw, ph = rect.w - 32, 10
    pygame.draw.rect(surface, (51, 65, 85), (px, py, pw, ph), border_radius=4)
    if total > 0:
        frac = min(1.0, done / total)
        pygame.draw.rect(surface, (37, 99, 235), (px, py, int(pw * frac), ph), border_radius=4)
        lbl = font_tiny.render(f"Treino: {done:,d}/{total:,d} ({frac * 100:.0f}%)".replace(",", "."), True, NN_LABEL)
    else:
        lbl = font_tiny.render("Modelo carregado (sem treino ativo)", True, NN_LABEL)
    surface.blit(lbl, (px, py + ph + 4))
    legend = "Azul = neg.  Vermelho = pos." + ("" if algo == "ppo" else "  Amarelo = ação")
    surface.blit(font_tiny.render(legend, True, (148, 163, 184)), (px, py + ph + 20))
