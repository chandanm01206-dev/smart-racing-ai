"""
engine.py – Core game engine: event loop, input, update, render pipeline.

Responsibilities:
  * Create and own pygame window
  * Handle keyboard input → player car commands
  * Update player + AI cars, camera, physics
  * Render: track → skids → cars → HUD
  * Expose game_state dict for the DQN agent
  * Return events (lap complete, collision, checkpoint)
"""

import pygame
import math
import random
from game.track  import Track
from game.car    import Car
from game.camera import Camera
from game.physics import (enforce_world_bounds, check_lap,
                           check_checkpoint, speed_effect_alpha)
from config import *


class GameEngine:
    """
    Main game engine.  Call step() once per frame; it returns
    a dict with the current game state.
    """

    def __init__(self):
        # Track + world
        self.track  = Track(WORLD_W, WORLD_H)
        sx, sy      = self.track.start_pos
        self.camera = Camera(SCREEN_W, SCREEN_H, WORLD_W, WORLD_H)

        # Cars – spawn AI slightly behind player
        offset = 70
        ang    = self.track.start_angle
        rad    = math.radians(ang)
        self.player = Car(sx, sy, ang, is_player=True)
        self.ai_car = Car(sx - math.cos(rad)*offset,
                          sy - math.sin(rad)*offset,
                          ang, is_player=False)

        # Lap tracking
        self._player_prev_prog = 0.0
        self._ai_prev_prog     = 0.0
        self._player_cp_passed: set[int] = set()
        self._ai_cp_passed:     set[int] = set()
        self._player_checkpoints_this_lap = 0
        self._ai_checkpoints_this_lap     = 0

        # Screen-shake / collision flash
        self._shake_frames  = 0
        self._flash_alpha   = 0
        self._flash_col     = (255, 60, 60)

        # Skid-mark surface (persistent, blitted over track)
        self._skid_surf = pygame.Surface((WORLD_W, WORLD_H), pygame.SRCALPHA)

        # Speed-vignette surface (resized each frame)
        self._vignette = self._make_vignette()

        # Mini-map surface
        self._mm_surf  = None   # built lazily
        self._mm_scale = 0.08

        # Nitro UI
        self.player_nitro_ready = True

        # Events
        self.events = {
            'player_lap': False,
            'ai_lap':     False,
            'collision':  False,
            'player_checkpoint': False,
            'ai_checkpoint':     False,
        }

    # ── Vignette / speed blur ─────────────────────────────────────────────────

    @staticmethod
    def _make_vignette() -> pygame.Surface:
        s = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        cx, cy = SCREEN_W // 2, SCREEN_H // 2
        max_r  = math.hypot(cx, cy)
        for r in range(int(max_r), 0, -4):
            alpha = int(80 * (1.0 - r / max_r) ** 3)
            pygame.draw.circle(s, (0, 0, 0, alpha), (cx, cy), r, 4)
        return s

    # ── Per-frame update ──────────────────────────────────────────────────────

    def process_input(self) -> dict:
        """Read keyboard state and apply to player car. Returns action dict."""
        keys  = pygame.key.get_pressed()
        action = {'accel': False, 'brake': False,
                  'left':  False, 'right': False, 'nitro': False}

        if keys[pygame.K_UP]   or keys[pygame.K_w]: action['accel'] = True
        if keys[pygame.K_DOWN] or keys[pygame.K_s]: action['brake'] = True
        if keys[pygame.K_LEFT] or keys[pygame.K_a]: action['left']  = True
        if keys[pygame.K_RIGHT]or keys[pygame.K_d]: action['right'] = True
        if keys[pygame.K_SPACE]:                     action['nitro'] = True

        return action

    def apply_player_action(self, action: dict):
        p = self.player
        if action['accel']:  p.accelerate()
        if action['brake']:  p.brake()
        if action['left']:   p.steer(-1)
        if action['right']:  p.steer(+1)
        if action['nitro']:  p.activate_nitro()

    def apply_ai_action(self, action_idx: int):
        """
        action_idx:
          0 = accelerate
          1 = brake
          2 = left
          3 = right
          4 = none
        """
        a = self.ai_car
        if   action_idx == 0: a.accelerate()
        elif action_idx == 1: a.brake()
        elif action_idx == 2: a.steer(-1)
        elif action_idx == 3: a.steer(+1)
        # 4 = no-op

    def step(self, ai_action: int = 4) -> dict:
        """
        Advance the game by one frame. Returns the full game_state.
        Must be called after process_input / apply_player_action.
        """
        self.events = {k: False for k in self.events}

        p   = self.player
        ai  = self.ai_car
        trk = self.track

        # Physics update
        p_on  = trk.is_on_track((p.x,  p.y))
        ai_on = trk.is_on_track((ai.x, ai.y))
        p.update(p_on)
        ai.update(ai_on)

        enforce_world_bounds(p)
        enforce_world_bounds(ai)

        # Lap + checkpoint detection
        if check_lap(p,  trk, self._player_prev_prog):
            self.events['player_lap'] = True
            self._player_cp_passed = set()
        if check_lap(ai, trk, self._ai_prev_prog):
            self.events['ai_lap'] = True
            self._ai_cp_passed = set()

        self._player_prev_prog = p.progress
        self._ai_prev_prog     = ai.progress

        for i, cp in enumerate(trk.checkpoints):
            if check_checkpoint(p,  cp, self._player_cp_passed, i):
                self.events['player_checkpoint'] = True
            if check_checkpoint(ai, cp, self._ai_cp_passed, i):
                self.events['ai_checkpoint'] = True

        # Car-to-car collision
        if p.collides_with(ai):
            p.apply_collision(ai)
            self.events['collision'] = True
            self._shake_frames = 12
            self._flash_alpha  = 180

        # Camera
        self.camera.follow(p.x, p.y)

        # Skid marks baked into persistent surface
        if not p_on and p.speed > 1.5:
            sx = int(p.x); sy = int(p.y)
            pygame.draw.circle(self._skid_surf, (10, 10, 10, 80), (sx, sy), 4)
        if not ai_on and ai.speed > 1.5:
            sx = int(ai.x); sy = int(ai.y)
            pygame.draw.circle(self._skid_surf, (10, 10, 10, 60), (sx, sy), 4)

        # Screen shake
        if self._shake_frames > 0:
            self._shake_frames -= 1
        if self._flash_alpha  > 0:
            self._flash_alpha  = max(0, self._flash_alpha - 15)

        return self.get_state()

    # ── Render pipeline ───────────────────────────────────────────────────────

    def render(self, surface: pygame.Surface):
        cam_x, cam_y = self.camera.offset

        # Screen-shake offset
        shake_x = random.randint(-4, 4) if self._shake_frames > 0 else 0
        shake_y = random.randint(-3, 3) if self._shake_frames > 0 else 0
        ox = cam_x - shake_x
        oy = cam_y - shake_y

        # 1 – Track
        self.track.draw(surface, ox, oy)

        # 2 – Skid marks (persistent surface)
        surface.blit(self._skid_surf, (-ox, -oy))

        # 3 – Cars
        self.player.draw(surface, ox, oy)
        self.ai_car.draw(surface, ox, oy)

        # 4 – Speed vignette
        alpha = speed_effect_alpha(self.player.speed, MAX_SPEED)
        if alpha > 0:
            vign = self._vignette.copy()
            vign.set_alpha(alpha)
            surface.blit(vign, (0, 0))

        # 5 – Collision flash
        if self._flash_alpha > 0:
            flash = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
            flash.fill((*self._flash_col, self._flash_alpha))
            surface.blit(flash, (0, 0))

        # 6 – Mini-map
        self._draw_minimap(surface)

    def _draw_minimap(self, surface: pygame.Surface):
        """Draw a small track overview in bottom-right corner."""
        sc   = self._mm_scale
        mm_w = int(WORLD_W * sc)
        mm_h = int(WORLD_H * sc)
        pad  = 12
        x0   = SCREEN_W - mm_w - pad
        y0   = SCREEN_H - mm_h - pad

        if self._mm_surf is None:
            self._mm_surf = pygame.transform.smoothscale(
                self.track.surface, (mm_w, mm_h))
            # Darken minimap
            dark = pygame.Surface((mm_w, mm_h), pygame.SRCALPHA)
            dark.fill((0, 0, 0, 100))
            self._mm_surf.blit(dark, (0, 0))

        # Background
        bg = pygame.Surface((mm_w + 6, mm_h + 6), pygame.SRCALPHA)
        bg.fill((8, 10, 18, 200))
        pygame.draw.rect(bg, C_ACCENT, bg.get_rect(), 1, border_radius=4)
        surface.blit(bg, (x0-3, y0-3))
        surface.blit(self._mm_surf, (x0, y0))

        # Player dot
        px = int(self.player.x * sc) + x0
        py = int(self.player.y * sc) + y0
        pygame.draw.circle(surface, C_PLAYER, (px, py), 4)
        pygame.draw.circle(surface, C_WHITE,  (px, py), 4, 1)

        # AI dot
        ax = int(self.ai_car.x * sc) + x0
        ay = int(self.ai_car.y * sc) + y0
        pygame.draw.circle(surface, C_AI,    (ax, ay), 4)
        pygame.draw.circle(surface, C_WHITE, (ax, ay), 4, 1)

    # ── State dict ────────────────────────────────────────────────────────────

    def get_state(self) -> dict:
        """Return a serialisable snapshot of the game state."""
        p, ai, trk = self.player, self.ai_car, self.track
        return {
            # Player
            'player_x':        p.x,
            'player_y':        p.y,
            'player_speed':    p.speed,
            'player_angle':    p.angle,
            'player_on_track': p.on_track,
            'player_lap':      p.lap,
            'player_progress': p.progress,
            'player_collisions': p.collisions,
            # AI
            'ai_x':            ai.x,
            'ai_y':            ai.y,
            'ai_speed':        ai.speed,
            'ai_on_track':     ai.on_track,
            'ai_lap':          ai.lap,
            'ai_progress':     ai.progress,
            # Track
            'dist_to_center':  trk.distance_to_center((p.x, p.y)),
            'track_angle':     trk.get_track_angle((p.x, p.y)),
            # Events
            'events':          dict(self.events),
            # State vectors
            'ai_state_vec':    ai.state_vector(trk, p),
            'player_state_vec': p.state_vector(trk, ai),
        }
