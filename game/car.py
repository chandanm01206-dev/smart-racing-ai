"""
car.py – Sprite-based 2D arcade car with full physics.

Physics model:
  * Velocity stored as (vx, vy) in world space
  * Speed-dependent turn rate (understeer at low speed)
  * Momentum / inertia via friction multiplier
  * Grass penalty, nitro boost, off-track detection
  * Smooth rotation via angular interpolation

Each car exposes a `state_vector()` compatible with the DQN state.
"""

import pygame
import math
from config import (MAX_SPEED, ACCELERATION, BRAKE_FORCE, FRICTION,
                    GRASS_FRICTION, TURN_SPEED, NITRO_MULT, NITRO_DURATION,
                    PLAYER_W, PLAYER_H, AI_W, AI_H,
                    C_PLAYER, C_AI, C_WHITE, C_BLACK)


def _make_car_surface(width: int, height: int,
                      body_col, accent_col,
                      window_col=(160, 200, 230)) -> pygame.Surface:
    """
    Draw a nice-looking top-down car sprite programmatically.
    The car faces UP (angle=0 means moving upward in pygame coords).
    """
    surf = pygame.Surface((width, height), pygame.SRCALPHA)
    w, h = width, height

    # Body
    body_rect = pygame.Rect(4, 6, w-8, h-12)
    pygame.draw.rect(surf, body_col, body_rect, border_radius=8)

    # Roof / cockpit
    roof_rect = pygame.Rect(8, h//4, w-16, h//2)
    pygame.draw.rect(surf, accent_col, roof_rect, border_radius=6)

    # Windscreen
    win_rect = pygame.Rect(10, h//4+4, w-20, 14)
    pygame.draw.rect(surf, window_col, win_rect, border_radius=4)

    # Headlights
    light_col = (255, 255, 200)
    pygame.draw.ellipse(surf, light_col, (6,   4, 10, 6))
    pygame.draw.ellipse(surf, light_col, (w-16, 4, 10, 6))

    # Tail lights
    pygame.draw.ellipse(surf, (220, 30, 30), (6,   h-10, 10, 6))
    pygame.draw.ellipse(surf, (220, 30, 30), (w-16, h-10, 10, 6))

    # Wheels
    wheel_col = (20, 20, 20)
    pygame.draw.rect(surf, wheel_col, (0,   8,  6, 16), border_radius=2)
    pygame.draw.rect(surf, wheel_col, (w-6, 8,  6, 16), border_radius=2)
    pygame.draw.rect(surf, wheel_col, (0,   h-24, 6, 16), border_radius=2)
    pygame.draw.rect(surf, wheel_col, (w-6, h-24, 6, 16), border_radius=2)

    return surf


class Car:
    """
    Top-down arcade car.

    angle convention: 0 = right, increases clockwise (pygame y-axis down).
    Facing direction stored as `self.angle` in degrees.
    """

    def __init__(self, x: float, y: float,
                 angle: float = 0.0,
                 is_player: bool = True):
        self.x = x
        self.y = y
        self.angle = angle          # degrees, 0=right CCW positive
        self.vx    = 0.0
        self.vy    = 0.0
        self.speed = 0.0

        self.is_player    = is_player
        self.on_track     = True
        self.nitro_frames = 0
        self.lap          = 0
        self.progress     = 0.0    # 0..1 along the track
        self.collisions   = 0
        self.total_dist   = 0.0    # odometer

        # Angular smoothing
        self._render_angle = angle

        # Skid marks list: list of (x,y) world positions
        self.skid_marks: list[tuple] = []

        # Build sprite surfaces
        if is_player:
            raw = _make_car_surface(PLAYER_W, PLAYER_H, C_PLAYER, (10, 80, 180))
        else:
            raw = _make_car_surface(AI_W, AI_H, C_AI, (160, 20, 20))

        # Raw surface faces up → rotate so 0° = right for pygame convention
        self._base_surf = pygame.transform.rotate(raw, 90)
        self.width  = PLAYER_W if is_player else AI_W
        self.height = PLAYER_H if is_player else AI_H

    # ── Physics ───────────────────────────────────────────────────────────────

    def accelerate(self, amount: float = 1.0):
        mult = NITRO_MULT if self.nitro_frames > 0 else 1.0
        force = ACCELERATION * amount * mult
        rad = math.radians(self.angle)
        self.vx += math.cos(rad) * force
        self.vy += math.sin(rad) * force

    def brake(self):
        spd = math.hypot(self.vx, self.vy)
        if spd > 0.05:
            factor = max(0.0, 1.0 - BRAKE_FORCE / max(spd, 0.001))
            self.vx *= factor
            self.vy *= factor

    def steer(self, direction: float):
        """
        direction: +1 = right / clockwise, -1 = left / counter-clockwise.
        Turn rate is proportional to speed (more responsive at speed).
        """
        spd = math.hypot(self.vx, self.vy)
        # Speed factor: 0 at standstill, 1 at max speed
        spd_factor = min(spd / MAX_SPEED, 1.0)
        # Minimum turn so car can always rotate a little
        rate = TURN_SPEED * (0.3 + 0.7 * spd_factor)
        self.angle += direction * rate

    def activate_nitro(self):
        if self.nitro_frames <= 0:
            self.nitro_frames = NITRO_DURATION

    def update(self, on_track: bool):
        """Advance physics one frame."""
        self.on_track = on_track

        # Grass friction
        fric = FRICTION if on_track else GRASS_FRICTION

        # Apply friction / drag
        self.vx *= fric
        self.vy *= fric

        # Clamp to max speed
        spd = math.hypot(self.vx, self.vy)
        max_spd = MAX_SPEED * (NITRO_MULT if self.nitro_frames > 0 else 1.0)
        if spd > max_spd:
            scale = max_spd / spd
            self.vx *= scale
            self.vy *= scale

        self.speed = math.hypot(self.vx, self.vy)

        # Move
        self.x += self.vx
        self.y += self.vy
        self.total_dist += self.speed

        # Nitro counter
        if self.nitro_frames > 0:
            self.nitro_frames -= 1

        # Record skid if off-track or heavy braking
        if not on_track and self.speed > 1.0:
            self.skid_marks.append((self.x, self.y))
            if len(self.skid_marks) > 800:
                self.skid_marks.pop(0)

        # Smooth render angle
        diff = ((self.angle - self._render_angle + 180) % 360) - 180
        self._render_angle += diff * 0.25

    def get_rect(self) -> pygame.Rect:
        return pygame.Rect(self.x - self.width//2,
                           self.y - self.height//2,
                           self.width, self.height)

    def collides_with(self, other: 'Car') -> bool:
        return self.get_rect().colliderect(other.get_rect())

    def apply_collision(self, other: 'Car'):
        """Simple elastic-ish bump response."""
        dx = self.x - other.x
        dy = self.y - other.y
        dist = math.hypot(dx, dy) or 1.0
        nx, ny = dx/dist, dy/dist
        # Push both apart
        overlap = ((self.width + other.width) // 2) - dist
        if overlap > 0:
            self.x  += nx * overlap * 0.55
            self.y  += ny * overlap * 0.55
            other.x -= nx * overlap * 0.55
            other.y -= ny * overlap * 0.55
        # Exchange some velocity along normal
        v_rel = (self.vx - other.vx)*nx + (self.vy - other.vy)*ny
        if v_rel > 0:
            self.vx  -= v_rel * 0.6 * nx
            self.vy  -= v_rel * 0.6 * ny
            other.vx += v_rel * 0.6 * nx
            other.vy += v_rel * 0.6 * ny
        self.collisions  += 1
        other.collisions += 1

    # ── Rendering ─────────────────────────────────────────────────────────────

    def draw(self, surface: pygame.Surface, cam_x: float, cam_y: float):
        # Rotate sprite (pygame rotates CCW, our angle is CW → negate)
        rotated = pygame.transform.rotate(self._base_surf, -self._render_angle)
        rect = rotated.get_rect(center=(int(self.x - cam_x),
                                        int(self.y - cam_y)))
        surface.blit(rotated, rect)

        # Nitro flame effect
        if self.nitro_frames > 0 and self.speed > 0.5:
            self._draw_nitro(surface, cam_x, cam_y)

    def _draw_nitro(self, surface, cam_x, cam_y):
        """Draw a simple flame trail behind the car."""
        flame_surf = pygame.Surface((20, 30), pygame.SRCALPHA)
        import random
        for i in range(8):
            rx = random.randint(4, 16)
            ry = random.randint(i*2, i*2+10)
            alpha = max(0, 200 - i*20)
            col = (255, 140-i*10, 0, alpha)
            pygame.draw.circle(flame_surf, col, (rx, ry), 4-i//3)
        rotated = pygame.transform.rotate(flame_surf, -self._render_angle + 180)
        rad = math.radians(self._render_angle)
        tx = self.x - math.cos(rad)*self.height//2 - cam_x
        ty = self.y - math.sin(rad)*self.height//2 - cam_y
        rect = rotated.get_rect(center=(int(tx), int(ty)))
        surface.blit(rotated, rect)

    def draw_skids(self, surface: pygame.Surface, cam_x: float, cam_y: float):
        for sx, sy in self.skid_marks:
            scx, scy = int(sx - cam_x), int(sy - cam_y)
            if 0 <= scx < surface.get_width() and 0 <= scy < surface.get_height():
                pygame.draw.circle(surface, (20, 20, 20, 120), (scx, scy), 3)

    # ── State vector for AI ───────────────────────────────────────────────────

    def state_vector(self, track, opponent: 'Car') -> list[float]:
        """
        Return a 12-element normalised state vector for the DQN.
        All values are in [0, 1] or [-1, 1] to ease learning.
        """
        spd       = self.speed / MAX_SPEED
        dist_c    = track.distance_to_center((self.x, self.y)) / track.half_w
        on_trk    = 1.0 if self.on_track else 0.0
        progress  = self.progress

        # Angle to track direction
        track_ang = track.get_track_angle((self.x, self.y))
        ang_diff  = ((self.angle - track_ang + 180) % 360) - 180
        norm_ang  = ang_diff / 180.0

        # Velocity components (normalised)
        vx_n = self.vx / MAX_SPEED
        vy_n = self.vy / MAX_SPEED

        # Relative opponent position
        opp_dx = (opponent.x - self.x) / 400.0
        opp_dy = (opponent.y - self.y) / 400.0
        opp_dist = math.hypot(opponent.x - self.x,
                               opponent.y - self.y) / 800.0
        opp_ahead = float(opponent.progress > self.progress)

        # Nitro available
        nitro = 1.0 if self.nitro_frames <= 0 else 0.0

        return [
            spd,          # 0: normalised speed
            dist_c,       # 1: distance from centre (0=centre)
            on_trk,       # 2: on track flag
            progress,     # 3: lap progress
            norm_ang,     # 4: heading error (-1..1)
            vx_n,         # 5: vx normalised
            vy_n,         # 6: vy normalised
            opp_dx,       # 7: opponent dx
            opp_dy,       # 8: opponent dy
            opp_dist,     # 9: opponent distance
            opp_ahead,    # 10: opponent is ahead
            nitro,        # 11: nitro ready
        ]
