"""
physics.py – Collision helpers, boundary enforcement, lap detection.

Separate from car.py so the engine can call these utilities without
coupling car logic to the world.
"""

import math
from config import WORLD_W, WORLD_H


def enforce_world_bounds(car, margin: int = 20):
    """Keep the car inside the world rectangle."""
    car.x = max(margin, min(car.x, WORLD_W - margin))
    car.y = max(margin, min(car.y, WORLD_H - margin))


def check_lap(car, track, prev_progress: float) -> bool:
    """
    Detect lap completion by watching for progress wrap-around.
    Returns True if a new lap was just completed.
    """
    curr = track.get_progress((car.x, car.y))
    car.progress = curr
    # Lap complete: progress went from near-1.0 back to near-0.0
    if prev_progress > 0.85 and curr < 0.15:
        car.lap += 1
        return True
    return False


def check_checkpoint(car, checkpoint: tuple, passed_set: set, cp_idx: int) -> bool:
    """
    Return True if the car just passed checkpoint cp_idx for the first time
    this lap. `passed_set` is mutated to track which checkpoints are done.
    """
    if cp_idx in passed_set:
        return False
    cx, cy, r = checkpoint
    dist = math.hypot(car.x - cx, car.y - cy)
    if dist <= r:
        passed_set.add(cp_idx)
        return True
    return False


def speed_effect_alpha(speed: float, max_speed: float) -> int:
    """Return alpha (0-80) for motion blur vignette based on speed ratio."""
    ratio = min(speed / max_speed, 1.0)
    return int(ratio * ratio * 80)
