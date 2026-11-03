import pytest
from src.action import Action, ActionType
from src.agents.base import AgentObservation
from src.agents.outer_state import OuterStateAgent
from src.agents.random_agent import RandomAgent
from src.agents.simple_heuristic import SimpleHeuristicAgent
from src.benchmarks.runner import BenchmarkRunner, run_single_game
from src.card import Card, Color


def test_random_agent_always_picks_legal():
    agent = RandomAgent(player_id=0, num_players=2, seed=42)
    result = run_single_game([RandomAgent, RandomAgent], seed=123)
    assert 0 <= result.score <= 25
    assert result.turn_count > 0


def test_outer_state_deterministic_play_on_certainty():
    agent = OuterStateAgent(player_id=0, num_players=2)

    # Force agent's slot 0 possibility to be exactly (Color.RED, 1)
    agent.tracker.beliefs[0][0].apply_color_hint(Color.RED, positive=True)
    agent.tracker.beliefs[0][0].apply_rank_hint(1, positive=True)

    # Fireworks at 0; Red 1 is a guaranteed safe play
    fireworks = {c: 0 for c in Color}
    from src.action import Action
    legal = [Action.play(0), Action.discard(0)]

    from src.agents.base import AgentObservation
    obs = AgentObservation(
        observer_id=0,
        num_players=2,
        current_player=0,
        partner_hands={1: [Card(Color.BLUE, 2)]},
        hand_sizes={0: 5, 1: 5},
        fireworks=fireworks,
        discard_pile=[],
        clue_tokens=8,
        life_tokens=3,
        deck_size=40,
        legal_actions=legal,
    )

    action = agent.act(obs)
    assert action.action_type == ActionType.PLAY
    assert action.card_index == 0


def test_runner_batch_execution():
    runner = BenchmarkRunner(agent_classes=[SimpleHeuristicAgent, SimpleHeuristicAgent], base_seed=100)
    summary = runner.evaluate(num_games=10, max_workers=2)

    assert summary["num_games"] == 10
    assert 0 <= summary["mean_score"] <= 25
    assert summary["duration_seconds"] > 0
    