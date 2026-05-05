"""
classifier.py – Thin adapter exposing a clean classify() interface.

Wraps BehaviorTracker so callers don't need to know the internals.
"""

from analysis.behavior import BehaviorTracker


class PlayerClassifier:
    """Simple facade around BehaviorTracker for external use."""

    def __init__(self):
        self._tracker = BehaviorTracker()

    def update(self, state: dict, action: dict):
        self._tracker.update(state, action)

    def classify(self) -> str:
        return self._tracker.classify()

    def stats(self) -> dict:
        return self._tracker.stats()
