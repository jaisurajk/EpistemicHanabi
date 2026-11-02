"""Uniformly random legal-action baseline."""

from __future__ import annotations

import random

from src.action import Action
from src.engine import HanabiState
from .base import BaseAgent


class RandomAgent(BaseAgent):
    def __init__(self, player_id: int, num_players: int = 2, seed: int | None = None):
        super().__init__(player_id, num_players)
        self.rng = random.Random(seed)

    def choose_action(self, game) -> Action:
        actions = self.legal_actions(game)
        if not actions:
            raise RuntimeError("no legal actions are available")
        return self.rng.choice(actions)
