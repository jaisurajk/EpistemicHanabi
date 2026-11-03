"""A deterministic Outer-State-style control heuristic."""

from __future__ import annotations

from src.action import Action, ActionType
from src.engine import HanabiState
from .base import BaseAgent


class SimpleHeuristicAgent(BaseAgent):
    """Play known-good cards, discard known-dead cards, then hint or discard.

    This is the control policy described in Osawa's Outer State strategy.  A
    hint is selected only when it marks a partner card that is currently
    playable or useless; otherwise the first legal hint is used as the
    baseline's information-gathering action.
    """

    def choose_action(self, game) -> Action:
        state = self.state_of(game)
        self.refresh_knowledge(state)
        actions = self.legal_actions(game)
        if not actions:
            raise RuntimeError("no legal actions are available")

        for action in actions:
            if action.action_type == ActionType.PLAY and self.knows_playable(action.card_index, state):
                return action

        for action in actions:
            if action.action_type == ActionType.DISCARD and self.knows_useless(action.card_index, state):
                return action

        hints = [a for a in actions if a.action_type in (ActionType.REVEAL_COLOR, ActionType.REVEAL_RANK)]
        if hints:
            useful = [hint for hint in hints if self._useful_hint(hint, state)]
            return (useful or hints)[0]

        discards = [a for a in actions if a.action_type == ActionType.DISCARD]
        if discards:
            return discards[0]
        return next(a for a in actions if a.action_type == ActionType.PLAY)

    def _useful_hint(self, hint: Action, state: HanabiState) -> bool:
        hand = state.hands[hint.target_player]
        for card in hand:
            matches = (hint.action_type == ActionType.REVEAL_COLOR and card.color == hint.color) or (
                hint.action_type == ActionType.REVEAL_RANK and card.rank == hint.rank
            )
            if matches and (self.playable(card, state.fireworks) or self.useless(card, state.fireworks)):
                return True
        return False


# Short name retained for callers that use the filename as the class name.
SimpleHeuristic = SimpleHeuristicAgent
