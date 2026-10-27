from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from src.card import Card, Color, create_standard_deck


COLOR_LIST: List[Color] = list(Color)
COLOR_TO_IDX: Dict[Color, int] = {c: i for i, c in enumerate(COLOR_LIST)}
IDX_TO_COLOR: Dict[int, Color] = {i: c for i, c in enumerate(COLOR_LIST)}

# Standard Hanabi card distribution: { (Color, rank): total_copies }
DECK_COMPOSITION: Dict[Tuple[Color, int], int] = Counter(
    (card.color, card.rank) for card in create_standard_deck()
)


class CardKnowledge:
    """
    Represents an agent's possibility space for a single card slot.
    Uses a 5x5 boolean matrix:
      - Rows (0..4): Color (R, Y, G, B, W)
      - Columns (0..4): Rank (1, 2, 3, 4, 5)
    """

    def __init__(self, matrix: Optional[np.ndarray] = None):
        if matrix is not None:
            self.matrix = matrix.copy()
        else:
            self.matrix = np.ones((5, 5), dtype=bool)

    @property
    def possible_colors(self) -> Set[Color]:
        row_mask = np.any(self.matrix, axis=1)
        return {IDX_TO_COLOR[i] for i, valid in enumerate(row_mask) if valid}

    @property
    def possible_ranks(self) -> Set[int]:
        col_mask = np.any(self.matrix, axis=0)
        return {col_idx + 1 for col_idx, valid in enumerate(col_mask) if valid}

    @property
    def is_determined(self) -> bool:
        return int(np.sum(self.matrix)) == 1

    @property
    def determined_card(self) -> Optional[Card]:
        if not self.is_determined:
            return None
        r_idx, c_idx = np.where(self.matrix)
        return Card(color=IDX_TO_COLOR[int(r_idx[0])], rank=int(c_idx[0]) + 1)

    def apply_color_hint(self, color: Color, positive: bool) -> None:
        idx = COLOR_TO_IDX[color]
        if positive:
            mask = np.zeros((5, 5), dtype=bool)
            mask[idx, :] = True
            self.matrix &= mask
        else:
            self.matrix[idx, :] = False

    def apply_rank_hint(self, rank: int, positive: bool) -> None:
        col_idx = rank - 1
        if positive:
            mask = np.zeros((5, 5), dtype=bool)
            mask[:, col_idx] = True
            self.matrix &= mask
        else:
            self.matrix[:, col_idx] = False

    def eliminate_card(self, color: Color, rank: int) -> None:
        self.matrix[COLOR_TO_IDX[color], rank - 1] = False


@dataclass
class EpistemicTracker:
    num_players: int
    observer_id: int
    # beliefs[player_id] contains a list of CardKnowledge objects matching current hand slots
    beliefs: Dict[int, List[CardKnowledge]] = field(default_factory=dict)

    def __post_init__(self):
        hand_size = 5 if self.num_players in (2, 3) else 4
        for p in range(self.num_players):
            self.beliefs[p] = [CardKnowledge() for _ in range(hand_size)]

    def observe_color_hint(self, target_player: int, color: Color, matched_indices: List[int]) -> None:
        target_hand_len = len(self.beliefs[target_player])
        matched_set = set(matched_indices)

        for slot_idx in range(target_hand_len):
            is_matched = slot_idx in matched_set
            self.beliefs[target_player][slot_idx].apply_color_hint(color, positive=is_matched)

    def observe_rank_hint(self, target_player: int, rank: int, matched_indices: List[int]) -> None:
        target_hand_len = len(self.beliefs[target_player])
        matched_set = set(matched_indices)

        for slot_idx in range(target_hand_len):
            is_matched = slot_idx in matched_set
            self.beliefs[target_player][slot_idx].apply_rank_hint(rank, positive=is_matched)

    def remove_card(self, player_idx: int, slot_idx: int) -> None:
        self.beliefs[player_idx].pop(slot_idx)

    def add_card(self, player_idx: int) -> None:
        self.beliefs[player_idx].append(CardKnowledge())

    def apply_card_exhaustion(self, visible_cards: List[Card]) -> None:
        """
        Eliminates (color, rank) combinations from the observer's own hand
        slots when all standard copies of that card have been observed.
        Visible cards include:
          1. Played fireworks cards
          2. Discard pile cards
          3. Partner's visible hand cards
        """
        seen_counts = Counter((c.color, c.rank) for c in visible_cards)

        for (color, rank), total_allowed in DECK_COMPOSITION.items():
            if seen_counts[(color, rank)] >= total_allowed:
                for slot_knowledge in self.beliefs[self.observer_id]:
                    slot_knowledge.eliminate_card(color, rank)
                    