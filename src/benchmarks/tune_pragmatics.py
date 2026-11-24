import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from src.agents.intentional import IntentionalAgent, PragmaticListener
from src.agents.outer_state import OuterStateAgent
from src.agents.pragmatic import GriceanClueAgent, GriceanClueScorer
from src.benchmarks.runner import BenchmarkRunner


@dataclass(frozen=True)
class PragmaticConfig:
    name: str
    play_reward: float = 10.0
    critical_save_reward: float = 8.0
    redundant_penalty: float = -5.0
    irrelevant_penalty: float = -2.0
    play_confidence_threshold: float = 0.50


class ConfiguredIntentionalAgent(IntentionalAgent):
    """Picklable factory wrapper binding hyperparameters for ProcessPoolExecutor."""

    config: PragmaticConfig = PragmaticConfig(name="default")

    def __init__(self, player_id: int, num_players: int):
        cfg = self.__class__.config
        scorer = GriceanClueScorer(
            play_reward=cfg.play_reward,
            critical_save_reward=cfg.critical_save_reward,
            redundant_penalty=cfg.redundant_penalty,
            irrelevant_penalty=cfg.irrelevant_penalty,
        )
        listener = PragmaticListener(
            play_confidence_threshold=cfg.play_confidence_threshold
        )
        super().__init__(
            player_id=player_id,
            num_players=num_players,
            scorer=scorer,
            listener=listener,
        )


def make_agent_class(cfg: PragmaticConfig):
    """Creates a module-level subclass bound to `cfg` so spawned workers can unpickle it."""
    cls_name = f"IntentionalAgent_{cfg.name}"
    cls = type(
        cls_name,
        (ConfiguredIntentionalAgent,),
        {"__module__": __name__, "config": cfg},
    )
    globals()[cls_name] = cls
    return cls


# Pre-register all ablation and grid classes at module import time for macOS spawn workers
NO_SAVE_AGENT_CLS = make_agent_class(
    PragmaticConfig(name="no_save", critical_save_reward=0.0)
)
FULL_DEFAULT_AGENT_CLS = make_agent_class(PragmaticConfig(name="full_default"))

IRRELEVANT_PENALTIES = [-2.0, -4.0, -6.0]
SAVE_REWARDS = [6.0, 8.0, 11.0]
THRESHOLDS = [0.35, 0.50, 0.75]

GRID_CONFIGS: List[Tuple[PragmaticConfig, Any]] = []
for _idx, (_irr_pen, _save_rew, _thresh) in enumerate(
    itertools.product(IRRELEVANT_PENALTIES, SAVE_REWARDS, THRESHOLDS)
):
    _cfg = PragmaticConfig(
        name=f"grid_{_idx}",
        play_reward=10.0,
        critical_save_reward=_save_rew,
        redundant_penalty=-5.0,
        irrelevant_penalty=_irr_pen,
        play_confidence_threshold=_thresh,
    )
    GRID_CONFIGS.append((_cfg, make_agent_class(_cfg)))


def run_ablation_study(num_games: int = 500, base_seed: int = 2026) -> None:
    print(f"=== PART 1: COMPONENT ABLATION ({num_games} paired games) ===")
    print(f"{'Variant':<34} | {'Mean':>6} | {'Std':>6} | {'Max':>4} | {'Strikeout':>9}")
    print("-" * 70)

    variants: List[Tuple[str, Any]] = [
        ("1. OuterState (Deductive Only)", OuterStateAgent),
        ("2. Speaker-Only (No Inversion)", GriceanClueAgent),
        ("3. Intentional (No Save Reward)", NO_SAVE_AGENT_CLS),
        ("4. Full Intentional (Default)", FULL_DEFAULT_AGENT_CLS),
    ]

    for label, agent_cls in variants:
        runner = BenchmarkRunner(
            agent_classes=[agent_cls, agent_cls], base_seed=base_seed
        )
        stats = runner.evaluate(num_games=num_games)
        print(
            f"{label:<34} | "
            f"{stats['mean_score']:>6.2f} | "
            f"{stats['std_score']:>6.2f} | "
            f"{int(stats['max_score']):>4d} | "
            f"{stats['strikeout_rate'] * 100:>8.1f}%"
        )
    print()


def run_hyperparameter_sweep(
    num_games: int = 500, base_seed: int = 2026
) -> PragmaticConfig:
    print(f"=== PART 2: HYPERPARAMETER GRID SWEEP ({num_games} paired games) ===")
    print(
        f"{'IrrelPen':>8} | {'SaveRew':>7} | {'Thresh':>6} | "
        f"{'Mean':>6} | {'Std':>6} | {'Strikeout':>9}"
    )
    print("-" * 58)

    results: List[Tuple[float, float, PragmaticConfig, Dict[str, Any]]] = []

    for cfg, agent_cls in GRID_CONFIGS:
        runner = BenchmarkRunner(
            agent_classes=[agent_cls, agent_cls], base_seed=base_seed
        )
        stats = runner.evaluate(num_games=num_games)
        results.append((stats["mean_score"], -stats["strikeout_rate"], cfg, stats))

        print(
            f"{cfg.irrelevant_penalty:>8.1f} | {cfg.critical_save_reward:>7.1f} | {cfg.play_confidence_threshold:>6.2f} | "
            f"{stats['mean_score']:>6.2f} | {stats['std_score']:>6.2f} | "
            f"{stats['strikeout_rate'] * 100:>8.1f}%"
        )

    results.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_mean, _, best_cfg, best_stats = results[0]

    print("\n=== OPTIMAL CONFIGURATION FOUND ===")
    print(
        f"irrelevant_penalty={best_cfg.irrelevant_penalty}, "
        f"critical_save_reward={best_cfg.critical_save_reward}, "
        f"play_confidence_threshold={best_cfg.play_confidence_threshold}"
    )
    print(
        f"Mean Score: {best_mean:.2f} ± {best_stats['std_score']:.2f} | "
        f"Max: {int(best_stats['max_score'])} | "
        f"Strikeout Rate: {best_stats['strikeout_rate'] * 100:.1f}%"
    )
    return best_cfg


if __name__ == "__main__":
    run_ablation_study(num_games=500, base_seed=2026)
    run_hyperparameter_sweep(num_games=500, base_seed=2026)
