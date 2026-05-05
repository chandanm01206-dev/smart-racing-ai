"""
trainer.py – Thin wrapper that orchestrates one DQN learning tick per frame.

Usage (called from main.py each frame):
    trainer.tick(prev_state_vec, action, reward, curr_state_vec, done)
"""

from ai.dqn_agent import DQNAgent
from ai.reward    import RewardCalculator


class Trainer:
    """
    Connects RewardCalculator → DQNAgent.
    Provides a single tick() method called once per frame.
    """

    def __init__(self, agent: DQNAgent):
        self.agent   = agent
        self.calc    = RewardCalculator()
        self._prev_s = None

    def select_action(self, state_vec: list[float]) -> int:
        return self.agent.select_action(state_vec)

    def tick(self, prev_state: list[float], action: int,
             game_state: dict, curr_state: list[float], done: bool):
        """
        Compute reward from game_state, store transition, train.
        """
        reward = self.calc.compute(game_state, action)
        self.agent.learn(prev_state, action, reward, curr_state, done)
        return reward

    def reset_episode(self):
        self.calc.reset()
        self._prev_s = None

    def adapt_style(self, style: str):
        self.agent.adapt_to_player_style(style)
