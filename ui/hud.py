"""
hud.py – In-game HUD overlay rendered on top of the game surface.

Layout:
  Top-left  : Speed gauge, Lap counter, Nitro bar
  Top-right : AI status (Learning / Exploiting), epsilon
  Bottom    : Player style badge
  Inline    : Reward graph (small sparkline)
"""

import pygame
import math
from config import (SCREEN_W, SCREEN_H, MAX_SPEED,
                    C_WHITE, C_BLACK, C_ACCENT, C_GREEN, C_RED,
                    C_YELLOW, C_ORANGE, C_PURPLE)


# ── Colour helpers ─────────────────────────────────────────────────────────────

STYLE_COLS = {
    "aggressive": (255,  80,  60),
    "defensive":  ( 60, 180, 255),
    "balanced":   ( 80, 220, 120),
}

AI_MODE_COLS = {
    True:  ( 80, 220, 120),   # Exploiting → green
    False: (255, 180,  50),   # Learning   → amber
}


def _get_font(size: int) -> pygame.font.Font:
    """Return a system font that definitely exists."""
    try:
        return pygame.font.SysFont("consolas", size, bold=True)
    except Exception:
        return pygame.font.Font(None, size)


class HUD:
    """
    All HUD drawing is done here.  Call draw() each frame after the
    game world has been rendered.
    """

    def __init__(self):
        self._f_large  = _get_font(32)
        self._f_medium = _get_font(22)
        self._f_small  = _get_font(16)
        self._f_tiny   = _get_font(13)

        # Reward sparkline buffer
        self._reward_history: list[float] = []
        self._MAX_SPARK = 120

        # Cached glass surfaces (re-created only when size changes)
        self._panel_cache: dict = {}

    # ── Glass-panel helper ────────────────────────────────────────────────────

    def _glass_panel(self, surface: pygame.Surface,
                     x: int, y: int, w: int, h: int,
                     border_col=C_ACCENT, alpha: int = 180,
                     radius: int = 12):
        """Draw a frosted-glass style rounded rectangle."""
        bg = pygame.Surface((w, h), pygame.SRCALPHA)
        bg.fill((8, 10, 20, alpha))
        pygame.draw.rect(bg, (*border_col, 140), bg.get_rect(),
                         2, border_radius=radius)
        surface.blit(bg, (x, y))

    # ── Speed gauge (circular arc) ────────────────────────────────────────────

    def _draw_speed_gauge(self, surface: pygame.Surface,
                          speed: float, cx: int, cy: int, r: int = 55):
        ratio = min(speed / MAX_SPEED, 1.0)
        # Background arc
        pygame.draw.circle(surface, (20, 25, 40), (cx, cy), r)
        pygame.draw.circle(surface, (40, 48, 70), (cx, cy), r, 3)

        # Coloured arc (anti-clockwise from bottom-left)
        start_a = math.radians(225)
        sweep   = math.radians(270 * ratio)
        col = (C_GREEN if ratio < 0.6 else
               C_YELLOW if ratio < 0.85 else C_RED)
        steps = max(4, int(ratio * 60))
        prev  = None
        for i in range(steps + 1):
            t   = i / max(steps, 1)
            ang = start_a - t * sweep
            px  = int(cx + (r-6) * math.cos(ang))
            py  = int(cy - (r-6) * math.sin(ang))
            if prev:
                pygame.draw.line(surface, col, prev, (px, py), 6)
            prev = (px, py)

        # Centre text
        spd_kmh = int(speed / MAX_SPEED * 280)
        txt = self._f_large.render(f"{spd_kmh}", True, C_WHITE)
        surface.blit(txt, txt.get_rect(center=(cx, cy - 6)))
        km_txt = self._f_tiny.render("km/h", True, (140, 160, 200))
        surface.blit(km_txt, km_txt.get_rect(center=(cx, cy + 18)))

    # ── Main draw method ──────────────────────────────────────────────────────

    def draw(self, surface: pygame.Surface, state: dict,
             agent, player_style: str, latest_reward: float):
        """Draw the complete HUD."""
        self._reward_history.append(latest_reward)
        if len(self._reward_history) > self._MAX_SPARK:
            self._reward_history.pop(0)

        # ── Top-left panel ────────────────────────────────────────────────────
        tl_w, tl_h = 190, 180
        self._glass_panel(surface, 12, 12, tl_w, tl_h)

        # Speed gauge
        self._draw_speed_gauge(surface, state['player_speed'],
                               cx=70, cy=90, r=58)

        # Lap counter
        lap_txt = self._f_medium.render(
            f"LAP  {state['player_lap'] + 1}", True, C_ACCENT)
        surface.blit(lap_txt, (130, 20))

        # Progress bar
        prog   = state['player_progress']
        bar_w  = 50
        bar_h  = 8
        bx, by = 130, 46
        pygame.draw.rect(surface, (30, 35, 55), (bx, by, bar_w, bar_h), border_radius=4)
        pygame.draw.rect(surface, C_ACCENT,
                         (bx, by, int(bar_w*prog), bar_h), border_radius=4)
        prog_lbl = self._f_tiny.render("PROGRESS", True, (120, 140, 180))
        surface.blit(prog_lbl, (bx, by - 14))

        # Nitro bar
        nitro_frames = state.get('player_nitro', 0)
        self._draw_nitro_bar(surface, nitro_frames, bx, by + 30)

        # ── Top-right panel ───────────────────────────────────────────────────
        tr_w, tr_h = 210, 140
        tr_x = SCREEN_W - tr_w - 12
        self._glass_panel(surface, tr_x, 12, tr_w, tr_h,
                          border_col=AI_MODE_COLS[agent.is_exploiting])

        mode_str = "EXPLOITING" if agent.is_exploiting else "LEARNING"
        mode_col = AI_MODE_COLS[agent.is_exploiting]
        mode_lbl = self._f_medium.render("AI STATUS", True, (120, 140, 180))
        surface.blit(mode_lbl, (tr_x + 14, 24))
        mode_val = self._f_large.render(mode_str, True, mode_col)
        surface.blit(mode_val, (tr_x + 14, 46))

        eps_lbl = self._f_tiny.render(
            f"epsilon  {agent.epsilon:.3f}", True, (160, 170, 200))
        surface.blit(eps_lbl, (tr_x + 14, 84))

        steps_lbl = self._f_tiny.render(
            f"steps    {agent.steps:,}", True, (160, 170, 200))
        surface.blit(steps_lbl, (tr_x + 14, 100))

        loss_lbl = self._f_tiny.render(
            f"loss     {agent.recent_avg_loss():.4f}", True, (160, 170, 200))
        surface.blit(loss_lbl, (tr_x + 14, 116))

        # ── Bottom centre – player style ──────────────────────────────────────
        self._draw_style_badge(surface, player_style)

        # ── Reward sparkline ──────────────────────────────────────────────────
        if len(self._reward_history) >= 4:
            self._draw_sparkline(surface, self._reward_history,
                                 x=12, y=SCREEN_H - 90,
                                 w=200, h=70,
                                 label="REWARD")

        # ── AI Lap counter (top-right, below main panel) ───────────────────
        ai_lap_txt = self._f_small.render(
            f"AI  LAP  {state['ai_lap'] + 1}", True, (200, 120, 120))
        surface.blit(ai_lap_txt, (tr_x + 14, 12 + tr_h + 8))

    # ── Nitro bar ─────────────────────────────────────────────────────────────

    def _draw_nitro_bar(self, surface, nitro_frames, x, y):
        from config import NITRO_DURATION
        w, h = 50, 8
        label = self._f_tiny.render("NITRO", True, (140, 120, 255))
        surface.blit(label, (x, y - 14))
        pygame.draw.rect(surface, (25, 28, 50), (x, y, w, h), border_radius=4)
        if nitro_frames <= 0:
            ratio = 1.0
            col   = (100, 60, 255)
        else:
            ratio = nitro_frames / NITRO_DURATION
            col   = (255, 100, 30)
        pygame.draw.rect(surface, col, (x, y, int(w*ratio), h), border_radius=4)
        tip = self._f_tiny.render("[SPACE]", True, (90, 80, 160))
        surface.blit(tip, (x, y + 12))

    # ── Style badge ───────────────────────────────────────────────────────────

    def _draw_style_badge(self, surface, style: str):
        col  = STYLE_COLS.get(style, C_WHITE)
        w, h = 260, 44
        x    = SCREEN_W // 2 - w // 2
        y    = SCREEN_H - h - 16

        bg = pygame.Surface((w, h), pygame.SRCALPHA)
        bg.fill((8, 10, 20, 190))
        pygame.draw.rect(bg, (*col, 180), bg.get_rect(), 2, border_radius=22)
        surface.blit(bg, (x, y))

        lbl  = self._f_small.render("PLAYER STYLE", True, (120, 140, 180))
        val  = self._f_large.render(style.upper(), True, col)
        surface.blit(lbl, lbl.get_rect(center=(SCREEN_W//2, y + 12)))
        surface.blit(val, val.get_rect(center=(SCREEN_W//2, y + 30)))

    # ── Reward sparkline ──────────────────────────────────────────────────────

    def _draw_sparkline(self, surface, data: list,
                        x: int, y: int, w: int, h: int, label: str = ""):
        self._glass_panel(surface, x, y, w, h, border_col=(80, 180, 120))

        if label:
            lbl = self._f_tiny.render(label, True, (100, 200, 140))
            surface.blit(lbl, (x + 8, y + 4))

        n    = len(data)
        if n < 2:
            return
        mn   = min(data)
        mx   = max(data)
        rng  = mx - mn or 1.0

        pts = []
        for i, v in enumerate(data):
            px = x + 8 + int((i / (n-1)) * (w - 16))
            py = y + h - 10 - int(((v - mn) / rng) * (h - 20))
            pts.append((px, py))

        if len(pts) >= 2:
            pygame.draw.lines(surface, (80, 220, 130), False, pts, 2)

        # Latest value
        latest = self._f_tiny.render(f"{data[-1]:.1f}", True, (80, 220, 130))
        surface.blit(latest, (x + w - 40, y + 4))

    # ── Damage/collision overlay ──────────────────────────────────────────────

    def draw_countdown(self, surface: pygame.Surface, n: int):
        """Big countdown number in centre of screen."""
        txt = self._f_large.render(str(n), True, C_YELLOW)
        surface.blit(txt, txt.get_rect(center=(SCREEN_W//2, SCREEN_H//2)))
