from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from src.action import Action, ActionType
from src.agents.base import AgentObservation, BaseAgent
from src.agents.pragmatic import GriceanClueScorer
from src.card import Card, Color
from src.epistemic import EpistemicTracker, IDX_TO_COLOR


class PragmaticListener:
    """
    Listener-side pragmatic inversion (Eger et al., 2017).
    Infers the speaker's cooperative intent (play vs. save) when receiving a clue,
    even when the card's exact identity is not 100% deductively determined.
    """

    def __init__(self, play_confidence_threshold: float = 0.35):
        self.play_confidence_threshold = play_confidence_threshold

    def _playable_probability(
        self, matrix: np.ndarray, fireworks: Dict[Color, int]
    ) -> float:
        """
        Computes the fraction of remaining epistemic possibilities in a card's
        5x5 matrix that are immediately playable on the current fireworks.
        """
        possible_pairs = np.argwhere(matrix)
        total = len(possible_pairs)
        if total == 0:
            return 0.0

        playable_count = 0
        for r_idx, c_idx in possible_pairs:
            color = IDX_TO_COLOR[int(r_idx)]
            rank = int(c_idx) + 1
            if fireworks[color] == rank - 1:
                playable_count += 1

        return playable_count / total

    def _critical_probability(
        self, matrix: np.ndarray, fireworks: Dict[Color, int]
    ) -> float:
        """
        Computes the fraction of remaining possibilities that represent a critical
        card (e.g., an unplayed 5) worth protecting from discard.
        """
        possible_pairs = np.argwhere(matrix)
        total = len(possible_pairs)
        if total == 0:
            return 0.0

        critical_count = 0
        for r_idx, c_idx in possible_pairs:
            color = IDX_TO_COLOR[int(r_idx)]
            rank = int(c_idx) + 1
            if rank == 5 and fireworks[color] < 5:
                critical_count += 1

        return critical_count / total

    def interpret_clue(
        self,
        touched_slots: List[int],
        own_beliefs: list,
        fireworks: Dict[Color, int],
        clue_tokens_before_hint: int,
    ) -> Tuple[Optional[int], Set[int]]:
        """
        Inverts a received clue under the Gricean Maxim of Relation:
        - Evaluates each touched slot's playable probability given current fireworks.
        - If a clue was given under low clue tokens (<= 3) and touches a likely 5 with
          low immediate playability, classifies it as a critical SAVE rather than a PLAY.
        - Otherwise, selects the touched slot with the highest playable probability
          as the speaker's intended PLAY target (preferring newest/rightmost slot on ties).

        Returns:
            (intended_play_slot, set_of_protected_save_slots)
        """
        if not touched_slots:
            return None, set()

        protected_saves: Set[int] = set()
        scored_slots: List[Tuple[float, int]] = []

        for slot in touched_slots:
            if slot >= len(own_beliefs):
                continue

            matrix = own_beliefs[slot].matrix
            p_play = self._playable_probability(matrix, fireworks)
            p_crit = self._critical_probability(matrix, fireworks)

            # Check for critical save intent (e.g., Rank 5 hint when clues are scarce)
            if p_crit >= 0.8 and p_play < 0.25 and clue_tokens_before_hint <= 3:
                protected_saves.add(slot)
                continue

            if p_play > 0.0:
                scored_slots.append((p_play, slot))

        if not scored_slots:
            return None, protected_saves

        # Sort by highest play probability; tie-break by newest card (highest slot index)
        scored_slots.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_prob, best_slot = scored_slots[0]

        if best_prob >= self.play_confidence_threshold or len(touched_slots) == 1:
            return best_slot, protected_saves

        return None, protected_saves


class IntentionalAgent(BaseAgent):
    """
    Week 5 Bidirectional Intentional Agent (Eger et al., 2017):
    1. Deductive Play: Plays any card guaranteed 100% safe by its 5x5 matrix.
    2. Pragmatic Play (Listener Inversion): Plays slots inferred as intended plays
       from partner clues under the Maxim of Relation.
    3. Pragmatic Clue Generation (Speaker): Uses GriceanClueScorer to emit
       high-utility hints.
    4. Chop-Aware Safe Discard: Discards confirmed useless cards, or oldest
       unprotected slot.
    """

    def __init__(
        self,
        player_id: int,
        num_players: int,
        scorer: Optional[GriceanClueScorer] = None,
        listener: Optional[PragmaticListener] = None,
    ):
        super().__init__(player_id=player_id, num_players=num_players)
        self.tracker = EpistemicTracker(num_players=num_players, observer_id=player_id)
        self.scorer = scorer if scorer is not None else GriceanClueScorer()
        self.listener = listener if listener is not None else PragmaticListener()

        # Listener state tracking across turns
        self.pragmatic_play_queue: List[int] = []
        self.protected_slots: Set[int] = set()
        self._last_observed_clues: int = 8

    def _sync_tracker(self, observation: AgentObservation) -> None:
        visible: List[Card] = list(observation.discard_pile)

        for color, top_rank in observation.fireworks.items():
            for r in range(1, top_rank + 1):
                visible.append(Card(color=color, rank=r))

        for hand in observation.partner_hands.values():
            visible.extend(hand)

        self.tracker.apply_card_exhaustion(visible)
        self._last_observed_clues = observation.clue_tokens

    def _is_card_guaranteed_playable(
        self, matrix: np.ndarray, fireworks: Dict[Color, int]
    ) -> bool:
        possible_pairs = np.argwhere(matrix)
        if len(possible_pairs) == 0:
            return False

        for r_idx, c_idx in possible_pairs:
            color = IDX_TO_COLOR[int(r_idx)]
            rank = int(c_idx) + 1
            if fireworks[color] != rank - 1:
                return False
        return True

    def _is_card_guaranteed_useless(
        self, matrix: np.ndarray, fireworks: Dict[Color, int]
    ) -> bool:
        possible_pairs = np.argwhere(matrix)
        if len(possible_pairs) == 0:
            return False

        for r_idx, c_idx in possible_pairs:
            color = IDX_TO_COLOR[int(r_idx)]
            rank = int(c_idx) + 1
            if fireworks[color] < rank:
                return False
        return True

    def receive_clue_for_self(
        self, touched_slots: List[int], fireworks: Dict[Color, int]
    ) -> None:
        """
        Hook called when another player gives a clue targeting this agent.
        Runs listener-side pragmatic inversion to update intended play/save state.
        """
        own_beliefs = self.tracker.beliefs[self.player_id]
        play_slot, save_slots = self.listener.interpret_clue(
            touched_slots=touched_slots,
            own_beliefs=own_beliefs,
            fireworks=fireworks,
            clue_tokens_before_hint=self._last_observed_clues,
        )
        self.protected_slots.update(save_slots)
        if play_slot is not None and play_slot not in self.pragmatic_play_queue:
            self.pragmatic_play_queue.append(play_slot)

    def _shift_indices_after_removal(self, removed_slot: int) -> None:
        """Adjusts tracked slot indices when a card is played or discarded from own hand."""
        self.pragmatic_play_queue = [
            (s - 1 if s > removed_slot else s)
            for s in self.pragmatic_play_queue
            if s != removed_slot
        ]
        self.protected_slots = {
            (s - 1 if s > removed_slot else s)
            for s in self.protected_slots
            if s != removed_slot
        }

    def act(self, observation: AgentObservation) -> Action:
        self._sync_tracker(observation)
        legal = observation.legal_actions
        own_beliefs = self.tracker.beliefs[self.player_id]
        play_actions = [a for a in legal if a.action_type == ActionType.PLAY]

        # 1. DEDUCTIVE PLAY: 100% certainty from 5x5 matrix
        for play_act in play_actions:
            slot = play_act.card_index
            if slot is not None and slot < len(own_beliefs):
                if self._is_card_guaranteed_playable(
                    own_beliefs[slot].matrix, observation.fireworks
                ):
                    return play_act

        # 2. PRAGMATIC PLAY (Listener Inversion): Play slot inferred from partner's hint
        # Verify the card isn't now guaranteed useless due to board changes
        while self.pragmatic_play_queue:
            target_slot = self.pragmatic_play_queue[0]
            if target_slot < len(own_beliefs) and not self._is_card_guaranteed_useless(
                own_beliefs[target_slot].matrix, observation.fireworks
            ):
                matching_play = next(
                    (a for a in play_actions if a.card_index == target_slot), None
                )
                if matching_play is not None:
                    return matching_play
            # Drop stale or obsolete pragmatic target
            self.pragmatic_play_queue.pop(0)

        # 3. PRAGMATIC CLUE (Speaker): Emit highest-utility clue under Maxim of Relation
        if observation.clue_tokens > 0:
            best_clue = self.scorer.select_best_clue(observation, self.tracker)
            if best_clue is not None and best_clue in legal:
                return best_clue

        # 4. CHOP-AWARE SAFE DISCARD
        discard_actions = [a for a in legal if a.action_type == ActionType.DISCARD]
        if discard_actions:
            # 4A: Discard any card proven obsolete
            for disc_act in discard_actions:
                slot = disc_act.card_index
                if slot is not None and slot < len(own_beliefs):
                    if self._is_card_guaranteed_useless(
                        own_beliefs[slot].matrix, observation.fireworks
                    ):
                        return disc_act

            # 4B: Discard oldest slot that is NOT marked as a protected critical save
            unprotected_discards = [
                a
                for a in discard_actions
                if a.card_index is not None and a.card_index not in self.protected_slots
            ]
            if unprotected_discards:
                return min(
                    unprotected_discards,
                    key=lambda a: a.card_index if a.card_index is not None else 0,
                )

            # 4C: Fallback to oldest slot if all cards are protected
            return min(
                discard_actions,
                key=lambda a: a.card_index if a.card_index is not None else 0,
            )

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
                if player_id == self.player_id:
                    self._shift_indices_after_removal(slot)
                    