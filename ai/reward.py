"""
reward.py – Reward shaping for the DQN racing agent.

All rewards are computed from the game_state dict emitted by GameEngine.step().
The reward is designed to encourage:
  * Staying on track
  * Driving fast
  * Completing checkpoints and laps
  * Smooth (non-erratic) driving
  * Overtaking the player

Heavy penalties for going off-track or crashing.
"""

from config import (R_ON_TRACK, R_SPEED_COEFF, R_OVERTAKE, R_CRASH,
                    R_OFF_TRACK, R_SMOOTH, R_CHECKPOINT, R_LAP, MAX_SPEED)


class RewardCalculator:
    """Stateful reward calculator (tracks previous step data)."""

    def __init__(self):
        self._prev_progress = 0.0
        self._prev_action   = 4      # no-op
        self._action_history: list[int] = []

    def compute(self, state: dict, action: int) -> float:
        reward = 0.0
        events = state['events']

        # 1. On-track reward
        if state['ai_on_track']:
            reward += R_ON_TRACK
        else:
            reward += R_OFF_TRACK

        # 2. Forward progress reward (speed component)
        spd = state['ai_speed']
        reward += R_SPEED_COEFF * (spd / MAX_SPEED) * 10

        # 3. Progress reward (fraction of track advanced this frame)
        curr_prog = state['ai_progress']
        prog_delta = curr_prog - self._prev_progress
        # Handle wrap-around
        if prog_delta < -0.5:
            prog_delta += 1.0
        if prog_delta > 0:
            reward += prog_delta * 30.0
        self._prev_progress = curr_prog

        # 4. Crash penalty
        if events.get('collision'):
            reward += R_CRASH

        # 5. Checkpoint bonus
        if events.get('ai_checkpoint'):
            reward += R_CHECKPOINT

        # 6. Lap completion bonus
        if events.get('ai_lap'):
            reward += R_LAP

        # 7. Overtake reward
        p_prog  = state['player_progress']
        ai_prog = state['ai_progress']
        # AI is ahead of player
        if ai_prog > p_prog:
            reward += R_OVERTAKE * 0.01   # continuous small bonus

        # 8. Smooth driving bonus (penalise erratic left-right oscillation)
        self._action_history.append(action)
        if len(self._action_history) > 10:
            self._action_history.pop(0)
        if len(self._action_history) >= 4:
            # Penalise: actions alternating 2-3-2-3 (left-right jitter)
            recent = self._action_history[-4:]
            if recent == [2, 3, 2, 3] or recent == [3, 2, 3, 2]:
                reward -= 2.0
            else:
                reward += R_SMOOTH * 0.1

        # 9. Centre-line proximity bonus
        dist_c = state['dist_to_center']
        from config import TRACK_WIDTH
        norm_dist = max(0.0, 1.0 - dist_c / TRACK_WIDTH)
        reward += norm_dist * 0.5

        self._prev_action = action
        return float(reward)

    def reset(self):
        self._prev_progress = 0.0
        self._prev_action   = 4
        self._action_history.clear()
