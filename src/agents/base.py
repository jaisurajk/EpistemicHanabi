"""Common interface and knowledge helpers for Hanabi agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Optional

from src.action import Action, ActionType
from src.card import Card, Color
from src.engine import HanabiState
from src.epistemic import EpistemicTracker


class BaseAgent(ABC):
    """Base class for agents that select one legal action from a state.

    Agents deliberately receive the public ``HanabiState`` only.  An agent's
    own hand is *not* consulted by the helper methods; decisions about it are
    made from its ``EpistemicTracker`` instead.
    """

    def __init__(self, player_id: int, num_players: int = 2):
        if player_id < 0 or player_id >= num_players:
            raise ValueError("player_id must identify one of the players")
        self.player_id = player_id
        self.num_players = num_players
        self.tracker = EpistemicTracker(num_players=num_players, observer_id=player_id)

    @abstractmethod
    def choose_action(self, game) -> Action:
        """Return a legal action for this agent in ``state``."""

    def act(self, game) -> Action:
        """Compatibility alias commonly used by simulation loops."""
        return self.choose_action(game)

    @staticmethod
    def state_of(game) -> HanabiState:
        return getattr(game, "state", game)

    def legal_actions(self, game) -> List[Action]:
        if hasattr(game, "get_legal_actions"):
            return list(game.get_legal_actions(self.player_id))
        return self._game_actions(game)

    def _game_actions(self, state: HanabiState) -> List[Action]:
        # HanabiState does not retain its game object, so callers may provide
        # a state with a ``legal_actions`` callback in tests, while the normal
        # game loop passes a state annotated by ``HanabiGame`` below.
        actions = getattr(state, "legal_actions", None)
        if callable(actions):
            return list(actions(self.player_id))
        raise ValueError("a HanabiGame or state.legal_actions callback is required")

    @staticmethod
    def playable(card: Card, fireworks: dict[Color, int]) -> bool:
        return fireworks[card.color] == card.rank - 1

    @staticmethod
    def useless(card: Card, fireworks: dict[Color, int]) -> bool:
        return fireworks[card.color] >= card.rank

    def possible_cards(self, slot: int) -> Iterable[Card]:
        knowledge = self.tracker.beliefs[self.player_id][slot]
        for color in knowledge.possible_colors:
            for rank in knowledge.possible_ranks:
                if knowledge.matrix[list(Color).index(color), rank - 1]:
                    yield Card(color, rank)

    def knows_playable(self, slot: int, state: HanabiState) -> bool:
        possibilities = list(self.possible_cards(slot))
        return bool(possibilities) and all(self.playable(card, state.fireworks) for card in possibilities)

    def knows_useless(self, slot: int, state: HanabiState) -> bool:
        possibilities = list(self.possible_cards(slot))
        return bool(possibilities) and all(self.useless(card, state.fireworks) for card in possibilities)

    def visible_cards(self, state: HanabiState) -> List[Card]:
        fireworks_cards = [Card(color, rank) for color, rank in state.fireworks.items() for rank in range(1, rank + 1)]
        partner_cards = [card for idx, hand in enumerate(state.hands) if idx != self.player_id for card in hand]
        return fireworks_cards + list(state.discard_pile) + partner_cards

    def refresh_knowledge(self, state: HanabiState) -> None:
        """Apply public card exhaustion information before making a decision."""
        self.tracker.apply_card_exhaustion(self.visible_cards(state))

