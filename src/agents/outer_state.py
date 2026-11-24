from typing import List, Optional, Tuple
import numpy as np

from src.action import Action, ActionType
from src.agents.base import BaseAgent, AgentObservation
from src.card import Card, Color
from src.epistemic import EpistemicTracker, IDX_TO_COLOR


class OuterStateAgent(BaseAgent):
    """
    Osawa Outer State Agent (Osawa 2015; Eger et al. 2017).
    Makes decisions strictly from literal deductive certainty using 5x5 possibility matrices.
    """

    def __init__(self, player_id: int, num_players: int):
        super().__init__(player_id, num_players)
        self.tracker = EpistemicTracker(num_players=num_players, observer_id=player_id)

    def _sync_tracker(self, observation: AgentObservation) -> None:
        """Syncs card exhaustion with all visible cards on the table and partner hands."""
        visible: List[Card] = list(observation.discard_pile)

        for color, top_rank in observation.fireworks.items():
            for r in range(1, top_rank + 1):
                visible.append(Card(color=color, rank=r))

        for hand in observation.partner_hands.values():
            visible.extend(hand)

        self.tracker.apply_card_exhaustion(visible)

    def _is_card_guaranteed_playable(self, matrix: np.ndarray, fireworks: dict) -> bool:
        """Returns True if every non-zero possibility in matrix is currently playable."""
        possible_pairs = np.argwhere(matrix)
        if len(possible_pairs) == 0:
            return False

        for r_idx, c_idx in possible_pairs:
            color = IDX_TO_COLOR[int(r_idx)]
            rank = int(c_idx) + 1
            if fireworks[color] != rank - 1:
                return False
        return True

    def _is_card_guaranteed_useless(self, matrix: np.ndarray, fireworks: dict) -> bool:
        """Returns True if every non-zero possibility in matrix is already satisfied by fireworks."""
        possible_pairs = np.argwhere(matrix)
        if len(possible_pairs) == 0:
            return False

        for r_idx, c_idx in possible_pairs:
            color = IDX_TO_COLOR[int(r_idx)]
            rank = int(c_idx) + 1
            if fireworks[color] < rank:
                return False
        return True

    def act(self, observation: AgentObservation) -> Action:
        self._sync_tracker(observation)
        legal = observation.legal_actions
        own_beliefs = self.tracker.beliefs[self.player_id]

        # 1. PLAY: Play any card that is 100% deductively safe
        play_actions = [a for a in legal if a.action_type == ActionType.PLAY]
        for play_act in play_actions:
            slot = play_act.card_index
            if slot is not None and slot < len(own_beliefs):
                if self._is_card_guaranteed_playable(own_beliefs[slot].matrix, observation.fireworks):
                    return play_act

        # 2. HINT: Provide missing rank/color information for partner's playable or critical cards
        if observation.clue_tokens > 0:
            playable_hints: List[Tuple[int, Action]] = []
            for p_id, hand in observation.partner_hands.items():
                partner_beliefs = self.tracker.beliefs[p_id]
                for idx, card in enumerate(hand):
                    if observation.fireworks[card.color] == card.rank - 1:
                        knowledge = partner_beliefs[idx]
                        if knowledge.is_determined and knowledge.determined_card == card:
                            continue  # Partner already knows this card

                        rank_known = bool(np.sum(knowledge.matrix.any(axis=0)) == 1)
                        color_known = bool(np.sum(knowledge.matrix.any(axis=1)) == 1)
                        rank_hint = Action.reveal_rank(p_id, card.rank)
                        color_hint = Action.reveal_color(p_id, card.color)

                        if not rank_known and rank_hint in legal:
                            playable_hints.append((card.rank, rank_hint))
                        elif not color_known and color_hint in legal:
                            playable_hints.append((card.rank, color_hint))

            if playable_hints:
                playable_hints.sort(key=lambda item: item[0])
                return playable_hints[0][1]

            # Priority 2B: Save a critical unplayable 5 from discard if clue tokens <= 3
            if observation.clue_tokens <= 3:
                for p_id, hand in observation.partner_hands.items():
                    partner_beliefs = self.tracker.beliefs[p_id]
                    for idx, card in enumerate(hand):
                        if card.rank == 5 and observation.fireworks[card.color] < 5:
                            knowledge = partner_beliefs[idx]
                            rank_known = bool(np.sum(knowledge.matrix.any(axis=0)) == 1)
                            if not rank_known:
                                save_hint = Action.reveal_rank(p_id, 5)
                                if save_hint in legal:
                                    return save_hint

        # 3. DISCARD: Discard guaranteed useless cards, or oldest unhinted slot
        discard_actions = [a for a in legal if a.action_type == ActionType.DISCARD]
        if discard_actions:
            for disc_act in discard_actions:
                slot = disc_act.card_index
                if slot is not None and slot < len(own_beliefs):
                    if self._is_card_guaranteed_useless(own_beliefs[slot].matrix, observation.fireworks):
                        return disc_act

            return min(discard_actions, key=lambda a: a.card_index if a.card_index is not None else 0)

        # 4. If DISCARD is illegal (clue_tokens == 8), give any legal informational clue instead of guessing
        clue_actions = [
            a for a in legal if a.action_type in (ActionType.REVEAL_COLOR, ActionType.REVEAL_RANK)
        ]
        if clue_actions:
            return clue_actions[0]

        # 5. Last-resort fallback
        if play_actions:
            return play_actions[0]

        return legal[0]

    def observe_turn_result(
        self,
        player_id: int,
        action: Action,
        drawn_card: Optional[Card] = None,
        played_successfully: Optional[bool] = None,
    ) -> None:
        if action.action_type in (ActionType.PLAY, ActionType.DISCARD):
            slot = action.card_index
            if slot is not None and slot < len(self.tracker.beliefs[player_id]):
                self.tracker.remove_card(player_id, slot)
                self.tracker.add_card(player_id)
