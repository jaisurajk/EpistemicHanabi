import numpy as np
import pytest

from src.card import Card, Color
from src.epistemic import CardKnowledge, EpistemicTracker


def test_card_knowledge_initial_state():
    ck = CardKnowledge()
    assert np.sum(ck.matrix) == 25
    assert not ck.is_determined
    assert len(ck.possible_colors) == 5
    assert len(ck.possible_ranks) == 5


def test_positive_and_negative_hint_updates():
    ck = CardKnowledge()

    # Positive hint: Color is Green
    ck.apply_color_hint(Color.GREEN, positive=True)
    assert ck.possible_colors == {Color.GREEN}
    assert np.sum(ck.matrix) == 5  # Only (Green, 1..5) remain

    # Positive hint: Rank is 3
    ck.apply_rank_hint(3, positive=True)
    assert ck.is_determined
    assert ck.determined_card == Card(Color.GREEN, 3)


def test_negative_hint_elimination():
    ck = CardKnowledge()
    ck.apply_color_hint(Color.BLUE, positive=False)
    assert Color.BLUE not in ck.possible_colors
    assert np.sum(ck.matrix) == 20


def test_epistemic_tracker_public_broadcast():
    tracker = EpistemicTracker(num_players=2, observer_id=0)

    # Clue: Player 1 has Red cards at slots 1 and 3
    tracker.observe_color_hint(target_player=1, color=Color.RED, matched_indices=[1, 3])

    # Slots 1 and 3 must only be Red
    assert tracker.beliefs[1][1].possible_colors == {Color.RED}
    assert tracker.beliefs[1][3].possible_colors == {Color.RED}

    # Slots 0, 2, 4 must NOT be Red
    assert Color.RED not in tracker.beliefs[1][0].possible_colors
    assert Color.RED not in tracker.beliefs[1][2].possible_colors
    assert Color.RED not in tracker.beliefs[1][4].possible_colors


def test_card_exhaustion_elimination():
    tracker = EpistemicTracker(num_players=2, observer_id=0)

    # In Hanabi, there is only one copy of each 5 per color.
    # If Blue 5 is in the discard pile, Player 0 cannot hold Blue 5.
    visible_cards = [Card(Color.BLUE, 5)]
    tracker.apply_card_exhaustion(visible_cards)

    for slot_knowledge in tracker.beliefs[0]:
        assert not slot_knowledge.matrix[3, 4]  # Blue is idx 3, Rank 5 is col 4


def test_card_exhaustion_multi_copy():
    tracker = EpistemicTracker(num_players=2, observer_id=0)

    # Rank 1 has 3 copies per color.
    # Exposing only 2 copies of Red 1 should NOT eliminate Red 1 yet.
    visible_two_copies = [Card(Color.RED, 1), Card(Color.RED, 1)]
    tracker.apply_card_exhaustion(visible_two_copies)
    assert tracker.beliefs[0][0].matrix[0, 0]  # Red 1 still possible

    # Exposing the third copy must eliminate Red 1 from all of Player 0's slots
    visible_three_copies = [Card(Color.RED, 1), Card(Color.RED, 1), Card(Color.RED, 1)]
    tracker.apply_card_exhaustion(visible_three_copies)
    for slot_knowledge in tracker.beliefs[0]:
        assert not slot_knowledge.matrix[0, 0]  # Red 1 eliminated
        