import concurrent.futures
from dataclasses import dataclass
import os
import random
import time
from typing import Dict, List, Optional, Type
import numpy as np

from src.action import ActionType
from src.agents.base import AgentObservation, BaseAgent
from src.card import Card
from src.engine import HanabiGame, HanabiState


@dataclass
class GameResult:
    seed: int
    score: int
    lives_left: int
    clues_left: int
    turn_count: int
    struck_out: bool


def create_observation(game: HanabiGame, player_id: int) -> AgentObservation:
    state: HanabiState = game.state
    partner_hands: Dict[int, List[Card]] = {
        p: list(state.hands[p]) for p in range(game.num_players) if p != player_id
    }
    hand_sizes: Dict[int, int] = {p: len(state.hands[p]) for p in range(game.num_players)}

    return AgentObservation(
        observer_id=player_id,
        num_players=game.num_players,
        current_player=state.current_player,
        partner_hands=partner_hands,
        hand_sizes=hand_sizes,
        fireworks=dict(state.fireworks),
        discard_pile=list(state.discard_pile),
        clue_tokens=state.clue_tokens,
        life_tokens=state.life_tokens,
        deck_size=len(state.deck),
        legal_actions=game.get_legal_actions(player_id),
        turns_remaining_after_empty=state.turns_remaining_after_empty,
    )


def run_single_game(agent_classes: List[Type[BaseAgent]], seed: int) -> GameResult:
    """Executes a single complete Hanabi game headlessly."""
    num_players = len(agent_classes)
    game = HanabiGame(num_players=num_players, seed=seed)
    agents = [agent_cls(player_id=i, num_players=num_players) for i, agent_cls in enumerate(agent_classes)]

    turn_count = 0
    max_turns = 200

    while not game.state.is_game_over and turn_count < max_turns:
        curr_p = game.state.current_player
        obs = create_observation(game, curr_p)
        action = agents[curr_p].act(obs)

        # Notify agents of hint updates before state mutates
        if action.action_type == ActionType.REVEAL_COLOR and action.target_player is not None and action.color is not None:
            target = action.target_player
            matches = [i for i, c in enumerate(game.state.hands[target]) if c.color == action.color]
            for a in agents:
                if hasattr(a, "tracker"):
                    a.tracker.observe_color_hint(target, action.color, matches)

        elif action.action_type == ActionType.REVEAL_RANK and action.target_player is not None and action.rank is not None:
            target = action.target_player
            matches = [i for i, c in enumerate(game.state.hands[target]) if c.rank == action.rank]
            for a in agents:
                if hasattr(a, "tracker"):
                    a.tracker.observe_rank_hint(target, action.rank, matches)

        game.step(action)

        # Notify agents of hand adjustments
        for a in agents:
            a.observe_turn_result(curr_p, action)

        turn_count += 1

    return GameResult(
        seed=seed,
        score=game.state.score,
        lives_left=game.state.life_tokens,
        clues_left=game.state.clue_tokens,
        turn_count=turn_count,
        struck_out=(game.state.life_tokens == 0),
    )


class BenchmarkRunner:
    """Runs parallel batch simulations across agent pairings."""

    def __init__(self, agent_classes: List[Type[BaseAgent]], base_seed: int = 1000):
        self.agent_classes = agent_classes
        self.base_seed = base_seed

    def evaluate(self, num_games: int = 1000, max_workers: Optional[int] = None) -> Dict[str, float]:
        if max_workers is None:
            max_workers = min(32, (os.cpu_count() or 1))

        seeds = [self.base_seed + i for i in range(num_games)]
        results: List[GameResult] = []

        start_time = time.time()
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(run_single_game, self.agent_classes, s) for s in seeds]
            for f in concurrent.futures.as_completed(futures):
                results.append(f.result())

        duration = time.time() - start_time
        scores = [r.score for r in results]
        strikeouts = [1 if r.struck_out else 0 for r in results]

        summary = {
            "num_games": float(num_games),
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "min_score": float(np.min(scores)),
            "max_score": float(np.max(scores)),
            "strikeout_rate": float(np.mean(strikeouts)),
            "duration_seconds": float(duration),
            "games_per_second": float(num_games / duration if duration > 0 else 0.0),
        }
        return summary


if __name__ == "__main__":
    from agents.outer_state import OuterStateAgent
    from src.agents.random_agent import RandomAgent

    print("Running 100 trials of OuterStateAgent self-play...")
    runner = BenchmarkRunner(agent_classes=[OuterStateAgent, OuterStateAgent], base_seed=42)
    stats = runner.evaluate(num_games=100)

    for k, v in stats.items():
        print(f"  {k:20s}: {v:.2f}")
        