from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from src.action import Action, ActionType
from src.agents.base import BaseAgent, AgentObservation
from src.card import Card, Color
from src.epistemic import EpistemicTracker, IDX_TO_COLOR


@dataclass
class ClueCandidate:
    action: Action
    target_player: int
    touched_slots: List[int]
    utility: float = 0.0


class GriceanClueScorer:
    """
    Evaluates candidate clues using Gricean Pragmatics (Maxim of Relation)
    following Eger et al. (2017).
    """

    def __init__(
        self,
        play_reward: float = 10.0,
        critical_save_reward: float = 8.0,
        redundant_penalty: float = -5.0,
        irrelevant_penalty: float = -2.0,
    ):
        self.play_reward = play_reward
        self.critical_save_reward = critical_save_reward
        self.redundant_penalty = redundant_penalty
        self.irrelevant_penalty = irrelevant_penalty

    def enumerate_candidate_clues(
        self, observation: AgentObservation
    ) -> List[ClueCandidate]:
        """Enumerates all legal color and rank clues for visible partner hands."""
        candidates: List[ClueCandidate] = []
        if observation.clue_tokens == 0:
            return candidates

        for p_id, hand in observation.partner_hands.items():
            seen_colors = {card.color for card in hand}
            for c in seen_colors:
                matched_slots = [i for i, card in enumerate(hand) if card.color == c]
                candidates.append(
                    ClueCandidate(
                        action=Action.reveal_color(p_id, c),
                        target_player=p_id,
                        touched_slots=matched_slots,
                    )
                )

            seen_ranks = {card.rank for card in hand}
            for r in seen_ranks:
                matched_slots = [i for i, card in enumerate(hand) if card.rank == r]
                candidates.append(
                    ClueCandidate(
                        action=Action.reveal_rank(p_id, r),
                        target_player=p_id,
                        touched_slots=matched_slots,
                    )
                )

        return candidates

    def score_candidate(
        self,
        candidate: ClueCandidate,
        observation: AgentObservation,
        tracker: EpistemicTracker,
    ) -> float:
        """
        Scores a clue candidate based on the Maxim of Relation:
        1. Prioritize immediate, safe playable cards (+play_reward)
        2. Penalize redundant clues if partner already knows card identity
        3. Protect critical unplayable cards (+critical_save_reward)
        4. Penalize irrelevant cards (-irrelevant_penalty)
        """
        target_hand = observation.partner_hands[candidate.target_player]
        target_beliefs = tracker.beliefs[candidate.target_player]
        score = 0.0

        for slot in candidate.touched_slots:
            card = target_hand[slot]
            is_playable = observation.fireworks[card.color] == card.rank - 1
            knowledge = target_beliefs[slot]

            already_known = knowledge.is_determined and knowledge.determined_card == card

            if is_playable:
                if already_known:
                    score += self.redundant_penalty
                else:
                    score += self.play_reward + (5 - card.rank) * 0.5
            else:
                is_critical = (card.rank == 5) and (observation.fireworks[card.color] < 5)
                if is_critical and not already_known:
                    score += self.critical_save_reward
                else:
                    score += self.irrelevant_penalty

        return score

    def select_best_clue(
        self, observation: AgentObservation, tracker: EpistemicTracker
    ) -> Optional[Action]:
        """Returns the highest-scoring legal clue, or None if no clue has positive utility."""
        candidates = self.enumerate_candidate_clues(observation)
        if not candidates:
            return None

        for cand in candidates:
            cand.utility = self.score_candidate(cand, observation, tracker)

        candidates.sort(key=lambda c: c.utility, reverse=True)
        best = candidates[0]

        if best.utility > 0.0:
            return best.action
        return None


class GriceanClueAgent(BaseAgent):
    """
    Week 4 Intermediate Agent:
    - Plays deductively safe cards (100% certainty via EpistemicTracker)
    - Uses GriceanClueScorer for proactive clue selection
    - Discards obsolete cards or oldest unhinted slot as fallback
    """

    def __init__(
        self,
        player_id: int,
        num_players: int,
        scorer: Optional[GriceanClueScorer] = None,
    ):
        super().__init__(player_id=player_id, num_players=num_players)
        self.tracker = EpistemicTracker(num_players=num_players, observer_id=player_id)
        self.scorer = scorer if scorer is not None else GriceanClueScorer()

    def _sync_tracker(self, observation: AgentObservation) -> None:
        visible: List[Card] = list(observation.discard_pile)

        for color, top_rank in observation.fireworks.items():
            for r in range(1, top_rank + 1):
                visible.append(Card(color=color, rank=r))

        for hand in observation.partner_hands.values():
            visible.extend(hand)

        self.tracker.apply_card_exhaustion(visible)

    def _is_card_guaranteed_playable(self, matrix: np.ndarray, fireworks: Dict[Color, int]) -> bool:
        possible_pairs = np.argwhere(matrix)
        if len(possible_pairs) == 0:
            return False

        for r_idx, c_idx in possible_pairs:
            color = IDX_TO_COLOR[int(r_idx)]
            rank = int(c_idx) + 1
            if fireworks[color] != rank - 1:
                return False
        return True

    def _is_card_guaranteed_useless(self, matrix: np.ndarray, fireworks: Dict[Color, int]) -> bool:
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

        # 1. PLAY: Guaranteed deductive play
        play_actions = [a for a in legal if a.action_type == ActionType.PLAY]
        for play_act in play_actions:
            slot = play_act.card_index
            if slot is not None and slot < len(own_beliefs):
                if self._is_card_guaranteed_playable(own_beliefs[slot].matrix, observation.fireworks):
                    return play_act

        # 2. HINT: Gricean clue selection
        if observation.clue_tokens > 0:
            best_clue = self.scorer.select_best_clue(observation, self.tracker)
            if best_clue is not None and best_clue in legal:
                return best_clue

        # 3. DISCARD: Safe discard fallback
        discard_actions = [a for a in legal if a.action_type == ActionType.DISCARD]
        if discard_actions:
            for disc_act in discard_actions:
                slot = disc_act.card_index
                if slot is not None and slot < len(own_beliefs):
                    if self._is_card_guaranteed_useless(own_beliefs[slot].matrix, observation.fireworks):
                        return disc_act

            return min(discard_actions, key=lambda a: a.card_index if a.card_index is not None else 0)

        # 4. Fallback: play oldest slot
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
