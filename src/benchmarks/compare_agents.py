import argparse
from typing import List, Optional, Type
from src.agents.base import BaseAgent
from src.agents.intentional import IntentionalAgent
from src.agents.outer_state import OuterStateAgent
from src.agents.pragmatic import GriceanClueAgent
from src.agents.random_agent import RandomAgent
from src.agents.simple_heuristic import SimpleHeuristicAgent
from src.benchmarks.runner import BenchmarkRunner


def resolve_agent(name: str) -> Type[BaseAgent]:
    mapping = {"random": RandomAgent, "simple": SimpleHeuristicAgent, "simple_heuristic": SimpleHeuristicAgent, "outer": OuterStateAgent, "outer_state": OuterStateAgent, "gricean": GriceanClueAgent, "gricean_speaker": GriceanClueAgent, "intentional": IntentionalAgent}
    key = name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unknown agent name: {name}")
    return mapping[key]


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agents", nargs="+", default=None)
    p.add_argument("--speaker", default=None)
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args(argv)
    if args.agents:
        pairings = [(f"{args.speaker} + {a}" if args.speaker else f"{a} (Self-Play)", [resolve_agent(args.speaker or a), resolve_agent(a)]) for a in args.agents]
    else:
        pairings = [("Random (Self-Play)", [RandomAgent, RandomAgent]), ("SimpleHeuristic (Self-Play)", [SimpleHeuristicAgent, SimpleHeuristicAgent]), ("OuterState (Self-Play)", [OuterStateAgent, OuterStateAgent]), ("GriceanSpeaker (Self-Play)", [GriceanClueAgent, GriceanClueAgent]), ("Intentional (Self-Play)", [IntentionalAgent, IntentionalAgent]), ("Intentional + OuterState", [IntentionalAgent, OuterStateAgent])]
    for name, classes in pairings:
        stats = BenchmarkRunner(agent_classes=classes, base_seed=args.seed).evaluate(num_games=args.games, max_workers=args.workers)
        print(f"{name:<28} | {stats['mean_score']:>6.2f} | {stats['std_score']:>6.2f} | {stats['strikeout_rate']*100:>8.1f}%")


if __name__ == "__main__":
    main()
