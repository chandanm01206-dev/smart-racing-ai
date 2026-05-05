"""
model.py – Deep Q-Network neural network architecture.

Architecture:
  Input  : STATE_SIZE features (normalised floats)
  Hidden : 3 × [Linear → LayerNorm → LeakyReLU]  (256 → 256 → 128 units)
  Output : NUM_ACTIONS Q-values

Uses Dueling DQN heads (value stream + advantage stream) for more stable
learning than a vanilla single-head DQN.
"""

import torch
import torch.nn as nn
from config import STATE_SIZE, NUM_ACTIONS


class DuelingDQN(nn.Module):
    """
    Dueling Deep Q-Network.

    Separates value V(s) from advantage A(s,a):
        Q(s,a) = V(s) + A(s,a) - mean(A(s,:))
    """

    def __init__(self,
                 state_size: int  = STATE_SIZE,
                 n_actions:  int  = NUM_ACTIONS,
                 hidden:     int  = 256):
        super().__init__()

        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden),
            nn.LayerNorm(hidden),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.1),
        )

        # Value stream → scalar
        self.value_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64,  1),
        )

        # Advantage stream → one value per action
        self.adv_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64,  n_actions),
        )

        # Weight initialisation (orthogonal → stable gradients)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=1.0)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.shared(x)
        value    = self.value_head(features)                    # (B, 1)
        adv      = self.adv_head(features)                     # (B, A)
        # Combine: Q = V + (A - mean(A))
        q = value + adv - adv.mean(dim=1, keepdim=True)        # (B, A)
        return q
