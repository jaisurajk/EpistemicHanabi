from src.agents.intentional import IntentionalAgent
from src.agents.outer_state import OuterStateAgent
from src.agents.pragmatic import GriceanClueAgent
from src.agents.random_agent import RandomAgent
from src.agents.simple_heuristic import SimpleHeuristicAgent
from src.benchmarks.runner import BenchmarkRunner


def main(num_games: int = 1000, base_seed: int = 2026) -> None:
    pairings = [
        ("Random (Self-Play)", [RandomAgent, RandomAgent]),
        ("SimpleHeuristic (Self-Play)", [SimpleHeuristicAgent, SimpleHeuristicAgent]),
        ("OuterState (Self-Play)", [OuterStateAgent, OuterStateAgent]),
        ("GriceanSpeaker (Self-Play)", [GriceanClueAgent, GriceanClueAgent]),
        ("Intentional (Self-Play)", [IntentionalAgent, IntentionalAgent]),
        ("Intentional + OuterState", [IntentionalAgent, OuterStateAgent]),
    ]

    print(f"Running {num_games}-game paired benchmark (base_seed={base_seed})...\n")
    print(f"{'Pairing':<28} | {'Mean':>6} | {'Std':>6} | {'Max':>4} | {'Strikeout':>9} | {'Games/s':>8}")
    print("-" * 74)

    for name, classes in pairings:
        runner = BenchmarkRunner(agent_classes=classes, base_seed=base_seed)
        stats = runner.evaluate(num_games=num_games)
        print(
            f"{name:<28} | "
            f"{stats['mean_score']:>6.2f} | "
            f"{stats['std_score']:>6.2f} | "
            f"{int(stats['max_score']):>4d} | "
            f"{stats['strikeout_rate'] * 100:>8.1f}% | "
            f"{stats['games_per_second']:>8.1f}"
        )


if __name__ == "__main__":
    main(num_games=1000)
