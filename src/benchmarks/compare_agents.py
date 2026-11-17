"""Compare self-play or a fixed speaker with different listeners on shared seeds.

Examples:
    python -m src.benchmarks.compare_agents --games 100 --workers 2
    python -m src.benchmarks.compare_agents --speaker gricean --agents outer gricean
    python -m src.benchmarks.compare_agents --agents src.agents.intentional:IntentionalAgent
"""
import argparse
import importlib
import json
from typing import Type

from src.agents.base import BaseAgent
from src.benchmarks.runner import BenchmarkRunner


AGENTS = {
    "random": "src.agents.random_agent:RandomAgent",
    "simple": "src.agents.simple_heuristic:SimpleHeuristicAgent",
    "outer": "src.agents.outer_state:OuterStateAgent",
    "gricean": "src.agents.pragmatic:GriceanClueAgent",
}


def resolve_agent(name: str) -> Type[BaseAgent]:
    """Allow new listener agents without hard-coding an unavailable implementation."""
    path = AGENTS.get(name, name)
    module_name, separator, class_name = path.partition(":")
    if not separator:
        raise ValueError(f"Unknown agent {name!r}; use an alias or module:ClassName")
    agent = getattr(importlib.import_module(module_name), class_name)
    if not isinstance(agent, type) or not issubclass(agent, BaseAgent):
        raise ValueError(f"{path} must be a BaseAgent subclass")
    return agent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", default=["random", "simple", "outer", "gricean"])
    parser.add_argument("--speaker", help="Fix player 0; candidates fill the remaining seats")
    parser.add_argument("--players", type=int, choices=range(2, 6), default=2)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", help="Optional JSON results file")
    args = parser.parse_args(argv)
    if args.games < 1 or (args.workers is not None and args.workers < 1):
        parser.error("games and workers must be positive")
    try:
        candidates = [(name, resolve_agent(name)) for name in args.agents]
        speaker = resolve_agent(args.speaker) if args.speaker else None
    except (ValueError, ImportError, AttributeError) as exc:
        parser.error(str(exc))
    results = []
    for name, agent in candidates:
        lineup = [agent] * args.players
        if speaker is not None:
            lineup[0] = speaker
        stats = BenchmarkRunner(lineup, base_seed=args.seed).evaluate(
            num_games=args.games, max_workers=args.workers
        )
        results.append({"agent": name, "speaker": args.speaker,
                        "players": args.players, "base_seed": args.seed, **stats})
        print(f"{name:24s} score={stats['mean_score']:.2f} "
              f"std={stats['std_score']:.2f} strikeouts={stats['strikeout_rate']:.1%}")
    if args.output:
        with open(args.output, "w") as stream:
            json.dump(results, stream, indent=2)
    return results


if __name__ == "__main__":
    main()
