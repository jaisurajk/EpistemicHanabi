import pytest

from src.action import Action, ActionType
from src.agents.pragmatic import GriceanClueAgent
from src.benchmarks import runner
from src.benchmarks.compare_agents import main, resolve_agent
from src.card import Color
from src.engine import HanabiGame


@pytest.mark.parametrize("with_callback", [True, False])
def test_trackers_follow_shrinking_hands_and_hidden_draws(monkeypatch, with_callback):
    game = HanabiGame(seed=7)
    game.state.deck = game.state.deck[:1]
    agents = []

    class CheckingAgent(GriceanClueAgent):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            agents.append(self)

        def act(self, observation):
            for agent in agents:
                for player, size in observation.hand_sizes.items():
                    assert len(agent.tracker.beliefs[player]) == size
            discards = [a for a in observation.legal_actions if a.action_type == ActionType.DISCARD]
            if discards:
                return discards[0]
            return next(a for a in observation.legal_actions if a.action_type == ActionType.REVEAL_RANK)

        def observe_turn_result(self, player_id, action, drawn_card=None, played_successfully=None):
            if player_id == self.player_id:
                assert drawn_card is None
            if with_callback:
                super().observe_turn_result(player_id, action, drawn_card, played_successfully)

    monkeypatch.setattr(runner, "HanabiGame", lambda **kwargs: game)
    runner.run_single_game([CheckingAgent, CheckingAgent], seed=7)
    for agent in agents:
        for player in range(2):
            assert len(agent.tracker.beliefs[player]) == len(game.state.hands[player])


def test_hint_updates_all_trackers(monkeypatch):
    game = HanabiGame(seed=4)
    game.state.turns_remaining_after_empty = 1
    action = Action.reveal_color(1, game.state.hands[1][0].color)
    agents = []

    class HintAgent(GriceanClueAgent):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            agents.append(self)

        def act(self, observation):
            return action

    monkeypatch.setattr(runner, "HanabiGame", lambda **kwargs: game)
    runner.run_single_game([HintAgent, HintAgent], seed=4)
    for agent in agents:
        for slot, card in enumerate(game.state.hands[1]):
            colors = agent.tracker.beliefs[1][slot].possible_colors
            if card.color == action.color:
                assert colors == {action.color}
            else:
                assert action.color not in colors
                assert colors == set(Color) - {action.color}


def test_comparison_uses_same_seeds_and_fixed_speaker(monkeypatch):
    calls = []

    def evaluate(self, num_games, max_workers):
        calls.append((self.agent_classes, self.base_seed, num_games))
        return dict(mean_score=1., std_score=0., strikeout_rate=0.)

    monkeypatch.setattr(runner.BenchmarkRunner, "evaluate", evaluate)
    main(["--agents", "outer", "gricean", "--speaker", "gricean", "--seed", "9", "--games", "2"])
    assert len(calls) == 2
    assert all(seed == 9 and games == 2 for _, seed, games in calls)
    assert all(classes[0] is GriceanClueAgent for classes, _, _ in calls)
    assert calls[0][0][1] is resolve_agent("outer")


def test_empty_benchmark_rejected():
    with pytest.raises(ValueError, match="positive"):
        runner.BenchmarkRunner([GriceanClueAgent] * 2).evaluate(0)
