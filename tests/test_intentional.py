import pytest
from src.action import Action, ActionType
from src.agents.base import AgentObservation
from src.agents.intentional import IntentionalAgent, PragmaticListener
from src.agents.outer_state import OuterStateAgent
from src.benchmarks.runner import BenchmarkRunner
from src.card import Card, Color


def _make_obs(
    observer_id: int = 0,
    fireworks: dict | None = None,
    clue_tokens: int = 8,
    legal_actions: list | None = None,
) -> AgentObservation:
    if fireworks is None:
        fireworks = {c: 0 for c in Color}
    if legal_actions is None:
        legal_actions = [
            Action.play(0),
            Action.play(1),
            Action.play(2),
            Action.play(3),
            Action.play(4),
            Action.discard(0),
            Action.discard(1),
            Action.discard(2),
            Action.discard(3),
            Action.discard(4),
        ]
    return AgentObservation(
        observer_id=observer_id,
        num_players=2,
        current_player=observer_id,
        partner_hands={1: [Card(Color.BLUE, 4), Card(Color.GREEN, 4)]},
        hand_sizes={0: 5, 1: 5},
        fireworks=fireworks,
        discard_pile=[],
        clue_tokens=clue_tokens,
        life_tokens=3,
        deck_size=40,
        legal_actions=legal_actions,
    )


def test_single_attribute_clue_triggers_pragmatic_play():
    """
    When a partner clues a single card with only color (e.g., 'Slot 2 is Red')
    while Red is at 0, OuterStateAgent cannot play it (ranks 1..5 all possible),
    but IntentionalAgent infers cooperative play intent and plays slot 2 immediately.
    """
    agent = IntentionalAgent(player_id=0, num_players=2)
    fireworks = {c: 0 for c in Color}

    # Partner reveals Color.RED on slot 2 only
    agent.tracker.observe_color_hint(target_player=0, color=Color.RED, matching_indices=[2])
    agent.receive_clue_for_self(touched_slots=[2], fireworks=fireworks)

    assert 2 in agent.pragmatic_play_queue

    obs = _make_obs(observer_id=0, fireworks=fireworks)
    chosen = agent.act(obs)

    assert chosen.action_type == ActionType.PLAY
    assert chosen.card_index == 2


def test_multi_card_clue_disambiguates_highest_playable_probability():
    """
    When a rank-2 clue touches slots 1 and 3, and slot 1 was previously narrowed
    to Red/Blue (where Red is at 1 -> playable) while slot 3 is Green/Yellow
    (both at 0 -> unplayable), listener inversion selects slot 1.
    """
    agent = IntentionalAgent(player_id=0, num_players=2)
    fireworks = {
        Color.RED: 1,
        Color.BLUE: 0,
        Color.GREEN: 0,
        Color.YELLOW: 0,
        Color.WHITE: 0,
    }

    # Narrow slot 1 to {Red, Blue} and slot 3 to {Green, Yellow}
    for c in (Color.GREEN, Color.YELLOW, Color.WHITE):
        agent.tracker.beliefs[0][1].apply_color_hint(c, positive=False)
    for c in (Color.RED, Color.BLUE, Color.WHITE):
        agent.tracker.beliefs[0][3].apply_color_hint(c, positive=False)

    # Partner gives Rank 2 hint touching slots 1 and 3
    agent.tracker.observe_rank_hint(target_player=0, rank=2, matching_indices=[1, 3])
    agent.receive_clue_for_self(touched_slots=[1, 3], fireworks=fireworks)

    assert agent.pragmatic_play_queue == [1]

    obs = _make_obs(observer_id=0, fireworks=fireworks)
    chosen = agent.act(obs)
    assert chosen.action_type == ActionType.PLAY
    assert chosen.card_index == 1


def test_low_clue_rank_5_hint_classified_as_critical_save():
    """
    A Rank 5 clue given when clue_tokens <= 3 and no stack is at 4 should be
    protected from chop discard rather than misplayed.
    """
    agent = IntentionalAgent(player_id=0, num_players=2)
    fireworks = {c: 0 for c in Color}
    obs = _make_obs(observer_id=0, fireworks=fireworks, clue_tokens=2)

    # Sync sets _last_observed_clues = 2
    agent._sync_tracker(obs)

    # Partner gives Rank 5 hint on slot 0 (chop)
    agent.tracker.observe_rank_hint(target_player=0, rank=5, matching_indices=[0])
    agent.receive_clue_for_self(touched_slots=[0], fireworks=fireworks)

    assert 0 not in agent.pragmatic_play_queue
    assert 0 in agent.protected_slots

    # With 0 clues left and no safe play, agent must discard slot 1 instead of protected chop slot 0
    zero_clue_obs = _make_obs(
        observer_id=0,
        fireworks=fireworks,
        clue_tokens=0,
        legal_actions=[Action.discard(0), Action.discard(1), Action.play(0)],
    )
    chosen = agent.act(zero_clue_obs)
    assert chosen.action_type == ActionType.DISCARD
    assert chosen.card_index == 1


def test_index_shift_after_card_removal():
    """Playing or discarding slot 0 shifts tracked pragmatic play/save indices left by 1."""
    agent = IntentionalAgent(player_id=0, num_players=2)
    agent.pragmatic_play_queue = [3]
    agent.protected_slots = {4}

    agent.observe_turn_result(player_id=0, action=Action.discard(0))

    assert agent.pragmatic_play_queue == [2]
    assert agent.protected_slots == {3}


def test_intentional_self_play_executes_cleanly():
    runner = BenchmarkRunner(
        agent_classes=[IntentionalAgent, IntentionalAgent], base_seed=777
    )
    summary = runner.evaluate(num_games=20, max_workers=2)
    assert summary["num_games"] == 20
    assert 0.0 <= summary["mean_score"] <= 25.0
