<!-- # EpistemicHanabi

**Bidirectional Gricean Pragmatics for Cooperative Game AI** (CMPM 244, UC Santa Cruz)

A modular Python implementation and empirical evaluation of an intentional AI for **Hanabi**, grounded in Eger et al. (2017) and Osawa (2015).

## 1. Final Benchmark Results (N = 1,000 Paired Games, base_seed=2026)

| Agent Pairing | Games | Mean | Std | Max | Strikeout | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random` + `Random` | 1,000 | 1.29 | 1.25 | 7 | 100.0% | 2,009.3 games/s |
| `SimpleHeuristic` (Self-Play) | 1,000 | 0.04 | 0.21 | 1 | 29.9% | 1,706.9 games/s |
| `OuterState` (Deductive) | 1,000 | **17.16** | 1.82 | 22 | **0.0%** | 986.0 games/s |
| `GriceanSpeaker` (Speaker-Only) | 1,000 | 8.58 | 2.34 | 15 | 1.8% | 912.7 games/s |
| `Intentional` (Bidirectional) | 1,000 | **14.50** | 4.37 | **23** | 27.7% | 941.5 games/s |
| `Intentional` + `OuterState` | 1,000 | 12.34 | 3.30 | 21 | 6.7% | 975.1 games/s |

## 2. Key Findings & Tuned Parameters

- **Listener Inversion (+5.92 pts / +69.0%):** Resolves single-attribute hints in one turn (`8.58` -> `14.50`, max `23`, and `25` in no-save ablation).
- **Zero-Strikeout Deductive Baseline (`17.16 +/- 1.82`):** Full visible-card exhaustion + complementary hinting achieves `0.0%` strikeouts.
- **Tuned Weights:** `play_reward = 10.0`, `critical_save_reward = 6.0`, `redundant_penalty = -5.0`, `irrelevant_penalty = -4.0`, `play_confidence_threshold = 0.35`.

## 3. Repository Structure

```text
EpistemicHanabi/
|-- pytest.ini
|-- requirements.txt
|-- README.md
|-- REPORT.md                    # Full CMPM 244 experimental write-up & error analysis
|-- src/
|   |-- card.py                  # Card dataclass, Color/Rank enums, 50-card deck
|   |-- action.py                # Action dataclass & ActionType enum
|   |-- engine.py                # Deterministic Hanabi state machine & action masking
|   |-- epistemic.py             # 5x5 boolean possibility matrices & EpistemicTracker
|   |-- agents/
|   |   |-- base.py              # BaseAgent interface & AgentObservation
|   |   |-- random_agent.py      # Uniform random baseline
|   |   |-- simple_heuristic.py  # Naive threshold baseline
|   |   |-- outer_state.py       # Osawa OuterStateAgent (deductive + card exhaustion)
|   |   |-- pragmatic.py         # GriceanClueScorer & GriceanClueAgent
|   |   +-- intentional.py       # PragmaticListener & bidirectional IntentionalAgent
|   +-- benchmarks/
|       |-- runner.py            # ProcessPoolExecutor harness & listener hooks
|       |-- compare_agents.py    # 1,000-game paired evaluation across 6 pairings
|       +-- tune_pragmatics.py   # 4-variant ablation & 27-point grid sweep
+-- tests/                       # 30 unit tests across engine, epistemic, agents, benchmarks
```

## 4. Setup & Reproduction

```bash
python3 -m venv cm244 && source cm244/bin/activate && pip install -r requirements.txt
pytest tests/ -v                            # 30 unit tests
python -m src.benchmarks.tune_pragmatics    # 500-game ablation & grid sweep
python -m src.benchmarks.compare_agents     # 1,000-game head-to-head benchmark
``` -->

# EpistemicHanabi

**Bidirectional Gricean Pragmatics for Cooperative Game AI** (CMPM 244, UC Santa Cruz)

A modular Python implementation, interactive visualizer, and empirical evaluation of an intentional AI for **Hanabi**, grounded in Eger et al. (2017) and Osawa (2015).

## 1. Final Benchmark Results (N = 1,000 Paired Games, base_seed=2026)

| Agent Pairing | Games | Mean | Std | Max | Strikeout | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random` + `Random` | 1,000 | 1.29 | 1.25 | 7 | 100.0% | 2,009.3 games/s |
| `SimpleHeuristic` (Self-Play) | 1,000 | 0.04 | 0.21 | 1 | 29.9% | 1,706.9 games/s |
| `OuterState` (Deductive) | 1,000 | **17.16** | 1.82 | 22 | **0.0%** | 986.0 games/s |
| `GriceanSpeaker` (Speaker-Only) | 1,000 | 8.58 | 2.34 | 15 | 1.8% | 912.7 games/s |
| `Intentional` (Bidirectional) | 1,000 | **14.50** | 4.37 | **23** | 27.7% | 941.5 games/s |
| `Intentional` + `OuterState` | 1,000 | 12.34 | 3.30 | 21 | 6.7% | 975.1 games/s |

## 2. Key Findings & Tuned Parameters

- **Listener Inversion (+5.92 pts / +69.0%):** Resolves single-attribute hints in one turn (`8.58` -> `14.50`, max `23`, and `25` in no-save ablation).
- **Zero-Strikeout Deductive Baseline (`17.16 +/- 1.82`):** Full visible-card exhaustion + complementary hinting achieves `0.0%` strikeouts.
- **Tuned Weights:** `play_reward = 10.0`, `critical_save_reward = 6.0`, `redundant_penalty = -5.0`, `irrelevant_penalty = -4.0`, `play_confidence_threshold = 0.35`.

## 3. Repository Structure

```text
EpistemicHanabi/
|-- pytest.ini
|-- requirements.txt
|-- README.md
|-- REPORT.md                    # Full CMPM 244 experimental write-up & error analysis
|-- app.py                       # Interactive Streamlit visualizer (Eger et al. Fig. 5 UI + 5x5 heatmaps)
|-- demo_trace.py                # Color-coded CLI turn-by-turn belief & pragmatic trace
|-- src/
|   |-- card.py                  # Card dataclass, Color/Rank enums, 50-card deck
|   |-- action.py                # Action dataclass & ActionType enum
|   |-- engine.py                # Deterministic Hanabi state machine & action masking
|   |-- epistemic.py             # 5x5 boolean possibility matrices & EpistemicTracker
|   |-- agents/
|   |   |-- base.py              # BaseAgent interface & AgentObservation
|   |   |-- random_agent.py      # Uniform random baseline
|   |   |-- simple_heuristic.py  # Naive threshold baseline
|   |   |-- outer_state.py       # Osawa OuterStateAgent (deductive + card exhaustion)
|   |   |-- pragmatic.py         # GriceanClueScorer & GriceanClueAgent
|   |   +-- intentional.py       # PragmaticListener & bidirectional IntentionalAgent
|   +-- benchmarks/
|       |-- runner.py            # ProcessPoolExecutor harness & listener hooks
|       |-- compare_agents.py    # 1,000-game paired evaluation across 6 pairings
|       +-- tune_pragmatics.py   # 4-variant ablation & 27-point grid sweep
+-- tests/                       # 30 unit tests across engine, epistemic, agents, benchmarks
