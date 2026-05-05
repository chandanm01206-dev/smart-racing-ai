"""
dqn_agent.py – Dueling Double DQN agent with online learning during gameplay.

Learning algorithm:
  * Double DQN: online net selects action, target net evaluates value
  * Target network hard-updated every TARGET_UPDATE steps
  * Epsilon-greedy exploration decaying from EPS_START → EPS_END
  * One gradient step per game frame after WARMUP_STEPS

The agent adapts its epsilon floor based on the detected player style
(injected from the behaviour analyser) so it stays competitive.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ai.model        import DuelingDQN
from ai.replay_buffer import ReplayBuffer
from config import (STATE_SIZE, NUM_ACTIONS, REPLAY_CAPACITY, BATCH_SIZE,
                    GAMMA, LR, EPS_START, EPS_END, EPS_DECAY,
                    TARGET_UPDATE, WARMUP_STEPS, DIFFICULTY, DIFFICULTY_EPS)


class DQNAgent:
    """
    Online Dueling Double DQN agent.

    Call select_action(state) every frame to get the AI's action.
    Call learn(state, action, reward, next_state, done) to train.
    """

    SAVE_PATH = "ai_checkpoint.pth"

    def __init__(self, difficulty: str = DIFFICULTY):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.online_net = DuelingDQN(STATE_SIZE, NUM_ACTIONS).to(self.device)
        self.target_net = DuelingDQN(STATE_SIZE, NUM_ACTIONS).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        # Optimiser + loss
        self.optimizer = optim.Adam(self.online_net.parameters(),
                                    lr=LR, eps=1e-5)
        self.loss_fn   = nn.SmoothL1Loss()   # Huber loss

        # Replay buffer
        self.memory = ReplayBuffer(REPLAY_CAPACITY)

        # Exploration
        self.epsilon     = EPS_START
        self.eps_min     = DIFFICULTY_EPS.get(difficulty, EPS_END)
        self.eps_decay   = EPS_DECAY

        # Counters + metrics
        self.steps       = 0
        self.train_steps = 0
        self.losses:     list[float] = []
        self.rewards:    list[float] = []
        self._ep_reward  = 0.0

        # Player-style adaptation
        self._style = "balanced"   # updated from behaviour analyser

        # Load checkpoint if available
        if os.path.exists(self.SAVE_PATH):
            self.load()

    # ── Action selection ──────────────────────────────────────────────────────

    def select_action(self, state: list[float]) -> int:
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randrange(NUM_ACTIONS)

        s = torch.tensor(state, dtype=torch.float32,
                         device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.online_net(s)
        return int(q.argmax(dim=1).item())

    @property
    def is_exploiting(self) -> bool:
        return self.epsilon < 0.25

    # ── Learning ──────────────────────────────────────────────────────────────

    def learn(self, state, action: int, reward: float,
              next_state, done: bool):
        """Store transition and (optionally) do one training step."""
        self.memory.push(state, action, reward, next_state, done)
        self._ep_reward += reward
        self.steps += 1

        if done:
            self.rewards.append(self._ep_reward)
            self._ep_reward = 0.0

        # Only train after warm-up and when buffer is big enough
        if self.steps < WARMUP_STEPS or not self.memory.ready:
            return

        self._train_step()

        # Decay epsilon
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

        # Sync target network
        if self.train_steps % TARGET_UPDATE == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

    def _train_step(self):
        states, actions, rewards, next_states, dones = \
            self.memory.sample(BATCH_SIZE)

        s  = torch.from_numpy(states).to(self.device)
        a  = torch.from_numpy(actions).to(self.device)
        r  = torch.from_numpy(rewards).to(self.device)
        ns = torch.from_numpy(next_states).to(self.device)
        d  = torch.from_numpy(dones).to(self.device)

        # Current Q-values
        q_curr = self.online_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # Double DQN target: online net selects action, target net evaluates
        with torch.no_grad():
            best_actions = self.online_net(ns).argmax(dim=1, keepdim=True)
            q_next       = self.target_net(ns).gather(1, best_actions).squeeze(1)
            q_target     = r + GAMMA * q_next * (1.0 - d)

        loss = self.loss_fn(q_curr, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.train_steps += 1
        self.losses.append(loss.item())

    # ── Style adaptation ──────────────────────────────────────────────────────

    def adapt_to_player_style(self, style: str):
        """
        Adjust AI aggressiveness based on player classification.
          Aggressive player → AI blocks (lower eps = more deliberate)
          Defensive player  → AI attacks (push eps down to exploit)
          Balanced          → standard schedule
        """
        self._style = style
        if style == "aggressive":
            self.eps_min = max(self.eps_min, 0.08)  # be more explorative
        elif style == "defensive":
            self.eps_min = 0.03                     # exploit hard
        else:
            self.eps_min = DIFFICULTY_EPS.get(DIFFICULTY, EPS_END)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self):
        torch.save({
            'online':    self.online_net.state_dict(),
            'target':    self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon':   self.epsilon,
            'steps':     self.steps,
            'rewards':   self.rewards,
            'losses':    self.losses,
        }, self.SAVE_PATH)

    def load(self):
        try:
            ckpt = torch.load(self.SAVE_PATH, map_location=self.device,
                              weights_only=False)
            self.online_net.load_state_dict(ckpt['online'])
            self.target_net.load_state_dict(ckpt['target'])
            self.optimizer.load_state_dict(ckpt['optimizer'])
            self.epsilon = ckpt.get('epsilon', self.epsilon)
            self.steps   = ckpt.get('steps',   self.steps)
            self.rewards  = ckpt.get('rewards', [])
            self.losses   = ckpt.get('losses',  [])
            print(f"[DQN] Loaded checkpoint – step {self.steps}, "
                  f"eps={self.epsilon:.3f}")
        except Exception as e:
            print(f"[DQN] Could not load checkpoint: {e}")

    # ── Metrics accessors ─────────────────────────────────────────────────────

    def recent_avg_reward(self, n: int = 50) -> float:
        if not self.rewards:
            return 0.0
        return float(np.mean(self.rewards[-n:]))

    def recent_avg_loss(self, n: int = 100) -> float:
        if not self.losses:
            return 0.0
        return float(np.mean(self.losses[-n:]))
