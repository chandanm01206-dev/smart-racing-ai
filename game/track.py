"""
track.py – Procedurally generated racing track drawn entirely in pygame.

The track is a closed Catmull-Rom spline loop. No external PNG needed – the
track is rendered to an off-screen surface each time the game starts, then
cached as game.track_surface for fast blitting.

Public API:
    Track(world_w, world_h) → creates the track
    track.draw(surface, camera_offset)
    track.get_progress(pos)      → 0..1 along the centre-line
    track.distance_to_center(pos)
    track.is_on_track(pos)
    track.checkpoints            → list of (cx, cy, radius)
    track.start_pos, track.start_angle
"""

import pygame
import math
import numpy as np
from config import (WORLD_W, WORLD_H, TRACK_WIDTH,
                    C_GRASS, C_GRASS_DARK, C_TRACK_DARK, C_TRACK_LIGHT,
                    C_ROAD_LINE, NUM_CHECKPOINTS)


# ── Catmull-Rom spline helpers ─────────────────────────────────────────────────

def _catmull_rom(p0, p1, p2, p3, t):
    """Return point on Catmull-Rom segment at parameter t ∈ [0,1]."""
    t2 = t * t
    t3 = t2 * t
    x = 0.5 * ((2*p1[0]) + (-p0[0]+p2[0])*t +
                (2*p0[0]-5*p1[0]+4*p2[0]-p3[0])*t2 +
                (-p0[0]+3*p1[0]-3*p2[0]+p3[0])*t3)
    y = 0.5 * ((2*p1[1]) + (-p0[1]+p2[1])*t +
                (2*p0[1]-5*p1[1]+4*p2[1]-p3[1])*t2 +
                (-p0[1]+3*p1[1]-3*p2[1]+p3[1])*t3)
    return (x, y)


def _spline_points(ctrl, steps_per_seg=40):
    """Expand control points into a dense list of (x,y) world positions."""
    pts = []
    n = len(ctrl)
    for i in range(n):
        p0 = ctrl[(i-1) % n]
        p1 = ctrl[i]
        p2 = ctrl[(i+1) % n]
        p3 = ctrl[(i+2) % n]
        for s in range(steps_per_seg):
            t = s / steps_per_seg
            pts.append(_catmull_rom(p0, p1, p2, p3, t))
    return pts


class Track:
    """Manages the track geometry, rendering, and spatial queries."""

    # Hand-crafted control points for a fun oval/figure-eight hybrid circuit
    _CTRL_POINTS = [
        (0.50, 0.12),   # top-centre
        (0.75, 0.15),
        (0.88, 0.25),
        (0.90, 0.40),
        (0.82, 0.52),
        (0.65, 0.55),
        (0.55, 0.62),
        (0.62, 0.72),
        (0.75, 0.80),
        (0.80, 0.88),
        (0.65, 0.92),
        (0.50, 0.90),
        (0.35, 0.92),
        (0.20, 0.88),
        (0.25, 0.80),
        (0.38, 0.72),
        (0.45, 0.62),
        (0.35, 0.55),
        (0.18, 0.52),
        (0.10, 0.40),
        (0.12, 0.25),
        (0.25, 0.15),
    ]

    def __init__(self, world_w: int, world_h: int):
        self.world_w = world_w
        self.world_h = world_h
        self.half_w  = TRACK_WIDTH      # driveable half-width

        # Scale control points to world coordinates
        ctrl = [(int(x * world_w), int(y * world_h))
                for x, y in self._CTRL_POINTS]

        # Build dense centre-line
        self.centre_line: list[tuple] = _spline_points(ctrl, steps_per_seg=60)
        n = len(self.centre_line)

        # Cumulative arc-length for progress calculation
        self._arc = [0.0]
        for i in range(1, n):
            dx = self.centre_line[i][0] - self.centre_line[i-1][0]
            dy = self.centre_line[i][1] - self.centre_line[i-1][1]
            self._arc.append(self._arc[-1] + math.hypot(dx, dy))
        self._total_length = self._arc[-1]

        # Build numpy array for fast nearest-point queries
        self._cl_np = np.array(self.centre_line, dtype=np.float32)

        # Starting position / angle (at the first ctrl point, heading right)
        self.start_pos   = (ctrl[0][0], ctrl[0][1] + 30)
        self.start_angle = 0.0

        # Build checkpoints evenly spaced along the track
        self.checkpoints = self._build_checkpoints(NUM_CHECKPOINTS)

        # Render to an off-screen surface (big – the whole world)
        self.surface = self._render_surface()

    # ── Checkpoint builder ────────────────────────────────────────────────────

    def _build_checkpoints(self, n: int) -> list[tuple]:
        """Place n checkpoints at even arc-length intervals."""
        cps = []
        step = self._total_length / n
        targets = [step * i for i in range(n)]
        idx = 0
        for t in targets:
            while idx < len(self._arc) - 1 and self._arc[idx] < t:
                idx += 1
            cx, cy = self.centre_line[idx]
            cps.append((int(cx), int(cy), int(self.half_w * 0.85)))
        return cps

    # ── Surface rendering ─────────────────────────────────────────────────────

    def _render_surface(self) -> pygame.Surface:
        surf = pygame.Surface((self.world_w, self.world_h))

        # ── Grass background ──
        surf.fill(C_GRASS)
        # subtle grass texture stripes
        for y in range(0, self.world_h, 12):
            col = C_GRASS if (y // 12) % 2 == 0 else C_GRASS_DARK
            pygame.draw.line(surf, col, (0, y), (self.world_w, y), 12)

        # ── Road body (thick dark band) ──
        pts = [(int(p[0]), int(p[1])) for p in self.centre_line]
        pygame.draw.lines(surf, C_TRACK_DARK,  True, pts, self.half_w * 2 + 6)
        pygame.draw.lines(surf, C_TRACK_LIGHT, True, pts, self.half_w * 2)

        # ── Road texture (alternating panels) ──
        step = 6
        for i in range(0, len(pts), step):
            col = C_TRACK_DARK if (i // step) % 2 == 0 else C_TRACK_LIGHT
            chunk = pts[i:i+step+1]
            if len(chunk) >= 2:
                pygame.draw.lines(surf, col, False, chunk, self.half_w * 2)

        # ── Kerbs (red/white stripes at edges) ──
        kerb_w = 12
        half = self.half_w
        for i, (cx, cy) in enumerate(self.centre_line):
            if i % 2 == 0:
                continue
            if i + 1 >= len(self.centre_line):
                continue
            nx, ny = self.centre_line[i+1]
            dx, dy = nx - cx, ny - cy
            length = math.hypot(dx, dy)
            if length < 0.001:
                continue
            nx2, ny2 = -dy / length, dx / length
            col = (220, 30, 30) if (i // 10) % 2 == 0 else (230, 230, 230)
            for side in (-1, 1):
                ox = nx2 * (half + kerb_w // 2) * side
                oy = ny2 * (half + kerb_w // 2) * side
                p1 = (int(cx + ox), int(cy + oy))
                p2 = (int(nx + ox), int(ny + oy))
                pygame.draw.line(surf, col, p1, p2, kerb_w)

        # ── Centre dashed line ──
        dash_len = 20
        gap_len  = 18
        acc = 0
        draw = True
        for i in range(1, len(pts)):
            dx = pts[i][0] - pts[i-1][0]
            dy = pts[i][1] - pts[i-1][1]
            seg = math.hypot(dx, dy)
            acc += seg
            while acc >= (dash_len if draw else gap_len):
                acc -= (dash_len if draw else gap_len)
                draw = not draw
            if draw:
                pygame.draw.line(surf, C_ROAD_LINE, pts[i-1], pts[i], 3)

        # ── Start/Finish line ──
        sx, sy = int(self.start_pos[0]), int(self.start_pos[1])
        for k in range(-5, 6):
            col = (255,255,255) if k % 2 == 0 else C_TRACK_DARK
            pygame.draw.line(surf, col,
                             (sx + k*8 - 40, sy - self.half_w),
                             (sx + k*8 - 40, sy + self.half_w), 8)

        # ── Checkpoint markers (subtle translucent lines) ──
        cp_surf = pygame.Surface((self.world_w, self.world_h), pygame.SRCALPHA)
        for cx, cy, r in self.checkpoints:
            pygame.draw.circle(cp_surf, (90, 200, 255, 40), (cx, cy), r, 3)
        surf.blit(cp_surf, (0, 0))

        return surf

    # ── Public query methods ──────────────────────────────────────────────────

    def draw(self, surface: pygame.Surface, cam_x: float, cam_y: float):
        """Blit the pre-rendered track surface offset by the camera."""
        surface.blit(self.surface, (-cam_x, -cam_y))

    def nearest_centre_index(self, pos) -> int:
        """Return index of the nearest point on the centre-line."""
        dx = self._cl_np[:, 0] - pos[0]
        dy = self._cl_np[:, 1] - pos[1]
        dist2 = dx*dx + dy*dy
        return int(np.argmin(dist2))

    def distance_to_center(self, pos) -> float:
        idx = self.nearest_centre_index(pos)
        cx, cy = self.centre_line[idx]
        return math.hypot(pos[0] - cx, pos[1] - cy)

    def is_on_track(self, pos) -> bool:
        return self.distance_to_center(pos) <= self.half_w

    def get_progress(self, pos) -> float:
        """Return normalised lap progress 0..1."""
        idx = self.nearest_centre_index(pos)
        return self._arc[idx] / self._total_length

    def get_track_angle(self, pos) -> float:
        """Return the track heading (degrees) at the point nearest to pos."""
        idx = self.nearest_centre_index(pos)
        n   = len(self.centre_line)
        nx  = self.centre_line[(idx+1) % n]
        px  = self.centre_line[(idx-1) % n]
        return math.degrees(math.atan2(nx[1]-px[1], nx[0]-px[0]))
