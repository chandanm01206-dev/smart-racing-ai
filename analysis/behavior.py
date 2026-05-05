"""
behavior.py – Real-time player behaviour tracker and style classifier.

Tracks a rolling window of player metrics:
  * Average speed
  * Collision frequency
  * Steering sharpness (rapid direction changes)

Classifies the player into:
  * "aggressive"  – high speed, lots of collisions, sharp steering
  * "defensive"   – slow, few collisions, smooth steering
  * "balanced"    – somewhere in between

The classification updates every BEHAVIOUR_WINDOW frames.
"""

from collections import deque
from config import BEHAVIOUR_WINDOW, MAX_SPEED


class BehaviorTracker:
    """
    Tracks per-frame player metrics in a rolling window and
    exposes `classify()` → str classification label.
    """

    def __init__(self, window: int = BEHAVIOUR_WINDOW):
        self.window = window
        # Rolling data
        self._speeds:     deque = deque(maxlen=window)
        self._collisions: deque = deque(maxlen=window)
        self._steers:     deque = deque(maxlen=window)
        self._prev_steer  = 0

        # Cached output
        self._style = "balanced"
        self._frame = 0
        self._update_every = 60   # re-classify every N frames

        # Detailed stats for UI
        self.avg_speed          = 0.0
        self.collision_rate     = 0.0
        self.steering_sharpness = 0.0

    def update(self, state: dict, action: dict):
        """Call once per frame with the player game state and input action."""
        self._speeds.append(state['player_speed'] / MAX_SPEED)

        # Collision flag
        col = 1 if state['events'].get('collision') else 0
        self._collisions.append(col)

        # Steer change
        left  = int(action.get('left',  False))
        right = int(action.get('right', False))
        steer = right - left   # -1, 0, +1
        sharp = abs(steer - self._prev_steer)
        self._steers.append(sharp)
        self._prev_steer = steer

        self._frame += 1
        if self._frame % self._update_every == 0:
            self._reclassify()

    def _reclassify(self):
        n = len(self._speeds)
        if n == 0:
            return

        self.avg_speed          = sum(self._speeds) / n
        self.collision_rate     = sum(self._collisions) / n * 100  # pct
        self.steering_sharpness = sum(self._steers) / n

        # Scoring (0=defensive, 1=aggressive for each dimension)
        speed_score  = self.avg_speed                         # 0..1
        col_score    = min(self.collision_rate / 5.0, 1.0)    # 5% = fully aggro
        steer_score  = min(self.steering_sharpness / 0.4, 1.0)

        aggro = (speed_score * 0.4 + col_score * 0.4 + steer_score * 0.2)

        if aggro > 0.60:
            self._style = "aggressive"
        elif aggro < 0.35:
            self._style = "defensive"
        else:
            self._style = "balanced"

    def classify(self) -> str:
        return self._style

    def stats(self) -> dict:
        return {
            'style':              self._style,
            'avg_speed_pct':      round(self.avg_speed * 100, 1),
            'collision_rate_pct': round(self.collision_rate, 2),
            'steer_sharpness':    round(self.steering_sharpness, 3),
        }
