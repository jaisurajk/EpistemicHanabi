import pytest
from src.action import Action, ActionType
from src.agents.base import AgentObservation
from src.agents.pragmatic import GriceanClueAgent, GriceanClueScorer
from src.card import Card, Color
from src.epistemic import EpistemicTracker


@pytest.fixture
def base_obs():
    fireworks = {c: 0 for c in Color}
    # Partner (player 1) holds Red 1 (playable), Blue 5 (critical save), Green 4 (irrelevant)
    partner_hand = [Card(Color.RED, 1), Card(Color.BLUE, 5), Card(Color.GREEN, 4)]
    legal_actions = [
        Action.reveal_color(1, Color.RED),
        Action.reveal_rank(1, 1),
        Action.reveal_color(1, Color.BLUE),
        Action.reveal_rank(1, 5),
        Action.reveal_color(1, Color.GREEN),
        Action.reveal_rank(1, 4),
    ]
    return AgentObservation(
        observer_id=0,
        num_players=2,
        current_player=0,
        partner_hands={1: partner_hand},
        hand_sizes={0: 3, 1: 3},
        fireworks=fireworks,
        discard_pile=[],
        clue_tokens=8,
        life_tokens=3,
        deck_size=40,
        legal_actions=legal_actions,
    )


def test_clue_enumeration(base_obs):
    scorer = GriceanClueScorer()
    candidates = scorer.enumerate_candidate_clues(base_obs)
    # 3 unique colors + 3 unique ranks = 6 candidate clues
    assert len(candidates) == 6


def test_playable_card_scores_higher_than_irrelevant(base_obs):
    scorer = GriceanClueScorer()
    tracker = EpistemicTracker(num_players=2, observer_id=0)

    candidates = scorer.enumerate_candidate_clues(base_obs)
    for c in candidates:
        c.utility = scorer.score_candidate(c, base_obs, tracker)

    # Red hint touches Red 1 (playable) -> positive utility
    red_cand = next(c for c in candidates if c.action.color == Color.RED)
    # Green hint touches Green 4 (unplayable, non-critical) -> negative utility
    green_cand = next(c for c in candidates if c.action.color == Color.GREEN)

    assert red_cand.utility > 0
    assert green_cand.utility < 0
    assert red_cand.utility > green_cand.utility


def test_redundant_clue_receives_penalty(base_obs):
    scorer = GriceanClueScorer()
    tracker = EpistemicTracker(num_players=2, observer_id=0)

    # Inform partner slot 0 is completely determined as Red 1
    tracker.beliefs[1][0].apply_color_hint(Color.RED, positive=True)
    tracker.beliefs[1][0].apply_rank_hint(1, positive=True)

    candidates = scorer.enumerate_candidate_clues(base_obs)
    red_cand = next(c for c in candidates if c.action.color == Color.RED)
    utility = scorer.score_candidate(red_cand, base_obs, tracker)

    # Redundant clue must receive a penalty
    assert utility == scorer.redundant_penalty


def test_gricean_clue_agent_selects_pragmatic_hint(base_obs):
    agent = GriceanClueAgent(player_id=0, num_players=2)
    action = agent.act(base_obs)

    # Agent should choose to give the Red or Rank 1 hint rather than discarding
    assert action.action_type in (ActionType.REVEAL_COLOR, ActionType.REVEAL_RANK)
    assert action.target_player == 1
    if action.action_type == ActionType.REVEAL_COLOR:
        assert action.color == Color.RED
    else:
        assert action.rank == 1
