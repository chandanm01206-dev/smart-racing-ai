"""
overlay.py – Full-screen overlays: start screen, pause, lap notification.
"""

import pygame
import math
from config import SCREEN_W, SCREEN_H, C_WHITE, C_ACCENT, C_YELLOW, C_RED


def _get_font(size: int, bold: bool = True) -> pygame.font.Font:
    try:
        return pygame.font.SysFont("consolas", size, bold=bold)
    except Exception:
        return pygame.font.Font(None, size)


class Overlay:
    """Static helper methods for drawing full-screen overlays."""

    _TITLE_F   = None
    _HEAD_F    = None
    _BODY_F    = None
    _SMALL_F   = None

    @classmethod
    def _fonts(cls):
        if cls._TITLE_F is None:
            cls._TITLE_F = _get_font(72)
            cls._HEAD_F  = _get_font(38)
            cls._BODY_F  = _get_font(26, bold=False)
            cls._SMALL_F = _get_font(18, bold=False)
        return cls._TITLE_F, cls._HEAD_F, cls._BODY_F, cls._SMALL_F

    @staticmethod
    def draw_start(surface: pygame.Surface, tick: int):
        """Animated start / title screen."""
        tf, hf, bf, sf = Overlay._fonts()

        # Dark gradient background
        bg = pygame.Surface((SCREEN_W, SCREEN_H))
        for y in range(SCREEN_H):
            t = y / SCREEN_H
            r = int(5  + 15 * t)
            g = int(8  + 12 * t)
            b = int(18 + 20 * t)
            pygame.draw.line(bg, (r, g, b), (0, y), (SCREEN_W, y))
        surface.blit(bg, (0, 0))

        # Animated race lines
        for i in range(6):
            offset = (tick * 4 + i * 120) % (SCREEN_W + 200) - 100
            alpha  = 30 + i * 10
            s = pygame.Surface((SCREEN_W, 3), pygame.SRCALPHA)
            s.fill((90, 200, 255, alpha))
            surface.blit(s, (-offset, 80 + i * 100))

        # Title
        title = tf.render("SMART RACING RIVAL", True, C_WHITE)
        sub   = hf.render("Real-Time Learning AI", True, C_ACCENT)
        surface.blit(title, title.get_rect(center=(SCREEN_W//2, SCREEN_H//2 - 80)))
        surface.blit(sub,   sub.get_rect(center=(SCREEN_W//2, SCREEN_H//2 - 20)))

        # Pulsing start text
        alpha = int(155 + 100 * math.sin(tick * 0.06))
        start = hf.render("Press  ENTER  to  Race", True, C_YELLOW)
        start.set_alpha(alpha)
        surface.blit(start, start.get_rect(center=(SCREEN_W//2, SCREEN_H//2 + 60)))

        # Controls
        controls = [
            "W / UP      – Accelerate",
            "S / DOWN   – Brake",
            "A / LEFT    – Turn Left",
            "D / RIGHT  – Turn Right",
            "SPACE       – Nitro Boost",
            "ESC          – Quit",
        ]
        for i, line in enumerate(controls):
            txt = sf.render(line, True, (140, 160, 200))
            surface.blit(txt, txt.get_rect(
                center=(SCREEN_W//2, SCREEN_H//2 + 130 + i*22)))

    @staticmethod
    def draw_lap_flash(surface: pygame.Surface, lap: int, alpha: int):
        """Brief lap-complete notification flash."""
        _, hf, _, _ = Overlay._fonts()
        overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, min(alpha, 120)))
        surface.blit(overlay, (0, 0))

        txt = hf.render(f"LAP  {lap}  COMPLETE!", True, C_YELLOW)
        txt.set_alpha(min(alpha * 2, 255))
        surface.blit(txt, txt.get_rect(center=(SCREEN_W//2, SCREEN_H//2)))

    @staticmethod
    def draw_pause(surface: pygame.Surface):
        """Semi-transparent pause screen."""
        _, hf, bf, _ = Overlay._fonts()
        dim = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 160))
        surface.blit(dim, (0, 0))

        txt = hf.render("PAUSED", True, C_WHITE)
        resume = bf.render("Press P to Resume", True, C_ACCENT)
        surface.blit(txt,   txt.get_rect(center=(SCREEN_W//2, SCREEN_H//2 - 20)))
        surface.blit(resume, resume.get_rect(center=(SCREEN_W//2, SCREEN_H//2 + 30)))
