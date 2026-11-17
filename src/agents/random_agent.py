import random
from typing import Optional
from src.action import Action
from src.agents.base import BaseAgent, AgentObservation


class RandomAgent(BaseAgent):
    """Uniformly samples from legal actions."""

    def __init__(self, player_id: int, num_players: int, seed: Optional[int] = None):
        super().__init__(player_id=player_id, num_players=num_players)
        self.rng = random.Random(seed)

    def act(self, observation: AgentObservation) -> Action:
        return self.rng.choice(observation.legal_actions)
    