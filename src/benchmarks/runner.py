"""Small, reproducible runner for agent-vs-agent games."""

from __future__ import annotations

from typing import Sequence

from src.engine import HanabiGame


def play_game(agents: Sequence, seed: int | None = None) -> int:
    game = HanabiGame(num_players=len(agents), seed=seed)
    while not game.state.is_game_over:
        player = game.state.current_player
        action = agents[player].choose_action(game)
        game.step(action)
    return game.state.score
