"""
replay_buffer.py – Fixed-capacity circular experience replay buffer.

Stores (state, action, reward, next_state, done) tuples and provides
random mini-batch sampling for DQN training.

Thread-safe enough for single-producer / single-consumer use.
"""

import random
import numpy as np
from collections import deque
from config import REPLAY_CAPACITY, BATCH_SIZE, STATE_SIZE


class ReplayBuffer:
    """Circular deque-based experience replay buffer."""

    def __init__(self, capacity: int = REPLAY_CAPACITY):
        self.capacity = capacity
        self._buf: deque = deque(maxlen=capacity)

    # ── Interface ─────────────────────────────────────────────────────────────

    def push(self, state, action: int, reward: float,
             next_state, done: bool):
        """Store a single transition."""
        self._buf.append((
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            float(done),
        ))

    def sample(self, batch_size: int = BATCH_SIZE):
        """
        Return a random batch as separate numpy arrays.
        Raises ValueError if buffer is smaller than batch_size.
        """
        if len(self._buf) < batch_size:
            raise ValueError("Buffer too small to sample.")
        batch = random.sample(self._buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.stack(states),
            np.array(actions,    dtype=np.int64),
            np.array(rewards,    dtype=np.float32),
            np.stack(next_states),
            np.array(dones,      dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def ready(self) -> bool:
        """True when we have enough samples for at least one mini-batch."""
        return len(self._buf) >= BATCH_SIZE
