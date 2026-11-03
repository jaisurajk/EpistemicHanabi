from src.action import ActionType
from src.agents.random_agent import RandomAgent
from src.agents.simple_heuristic import SimpleHeuristicAgent
from src.engine import HanabiGame


def test_random_agent_returns_legal_action():
    game = HanabiGame(num_players=2, seed=1)
    action = RandomAgent(0, seed=1).choose_action(game)
    assert action in game.get_legal_actions(0)


def test_simple_heuristic_plays_known_playable_card():
    game = HanabiGame(num_players=2, seed=1)
    game.state.hands[0][0] = game.state.hands[0][0].__class__(game.state.hands[0][0].color, 1)
    agent = SimpleHeuristicAgent(0)
    agent.tracker.beliefs[0][0].apply_color_hint(game.state.hands[0][0].color, True)
    agent.tracker.beliefs[0][0].apply_rank_hint(1, True)
    action = agent.choose_action(game)
    assert action.action_type == ActionType.PLAY
    assert action.card_index == 0
