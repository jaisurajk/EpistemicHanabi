from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional
from src.card import Card, Color
from src.action import Action


@dataclass(frozen=True)
class AgentObservation:
    """State visible to an individual agent at turn t."""
    observer_id: int
    num_players: int
    current_player: int
    partner_hands: Dict[int, List[Card]]     # player_id -> visible Card list (excludes observer)
    hand_sizes: Dict[int, int]               # player_id -> number of cards in hand
    fireworks: Dict[Color, int]              # Current top rank on each firework stack (0..5)
    discard_pile: List[Card]                 # All discarded / struck cards
    clue_tokens: int                         # Remaining clue tokens (0..8)
    life_tokens: int                         # Remaining life tokens (1..3)
    deck_size: int                           # Cards remaining in draw deck
    legal_actions: List[Action]              # Masked legal moves for this turn
    turns_remaining_after_empty: Optional[int] = None


class BaseAgent(ABC):
    """Abstract base class for all Hanabi agents."""

    def __init__(self, player_id: int, num_players: int):
        self.player_id = player_id
        self.num_players = num_players

    @abstractmethod
    def act(self, observation: AgentObservation) -> Action:
        """Select an action from observation.legal_actions."""
        pass

    def observe_turn_result(
        self,
        player_id: int,
        action: Action,
        drawn_card: Optional[Card] = None,
        played_successfully: Optional[bool] = None,
    ) -> None:
        """Optional hook for internal state updates."""
        pass
