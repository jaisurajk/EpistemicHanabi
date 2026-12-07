from typing import Type
from src.action import Action, ActionType
from src.agents.base import BaseAgent
from src.agents.intentional import IntentionalAgent
from src.agents.outer_state import OuterStateAgent
from src.benchmarks.runner import create_observation
from src.card import Color
from src.engine import HanabiGame

ANSI = {"R": "\033[91m", "Y": "\033[93m", "G": "\033[92m", "B": "\033[94m", "W": "\033[97m", "RST": "\033[0m", "BOLD": "\033[1m", "DIM": "\033[2m"}

def c_card(c) -> str:
    k = c.color.name[0]
    return f"{ANSI['BOLD']}{ANSI[k]}{k}{c.rank}{ANSI['RST']}"

def fmt_hand(cards) -> str:
    return " ".join(f"[{i}:{c_card(c)}]" for i, c in enumerate(cards))

def fmt_act(act: Action, hand) -> str:
    if act.action_type == ActionType.PLAY:
        return f"PLAY slot {act.card_index} ({c_card(hand[act.card_index])})"
    if act.action_type == ActionType.DISCARD:
        return f"DISCARD slot {act.card_index} ({c_card(hand[act.card_index])})"
    attr = act.color.name if act.action_type == ActionType.REVEAL_COLOR else f"RANK {act.rank}"
    return f"HINT {attr} -> P{act.target_player}"

def show_matrix(agent, p, slot, fw):
    m = agent.tracker.beliefs[p][slot].matrix
    rows = [f"{ANSI[c.name[0]]}{c.name[0]}:" + "".join("★" if m[i, r-1] and r == fw[c]+1 else ("✓" if m[i, r-1] else "·") for r in [1,2,3,4,5]) + ANSI["RST"] for i, c in enumerate(Color)]
    print(f"       5x5 Belief[P{p} slot {slot}] (★=playable, ✓=possible, ·=pruned): " + "  ".join(rows))

def trace_pair(title: str, cls: Type[BaseAgent], seed: int = 2026, turns: int = 8) -> dict:
    print(f"\n{ANSI['BOLD']}{title} (seed={seed}){ANSI['RST']}\n" + "-" * 72)
    game = HanabiGame(num_players=2, seed=seed)
    agents = [cls(0, 2), cls(1, 2)]
    for t in range(1, turns + 1):
        if game.state.is_game_over:
            break
        p = game.state.current_player
        obs = create_observation(game, p)
        act = agents[p].act(obs)
        fw_str = " ".join(f"{ANSI[c.name[0]]}{c.name[0]}:{r}{ANSI['RST']}" for c, r in game.state.fireworks.items())
        print(f"T{t:02d} P{p} | Clues:{obs.clue_tokens} Lives:{obs.life_tokens} FW:[{fw_str}] | Hand: {fmt_hand(game.state.hands[p])}")
        print(f"    -> {fmt_act(act, game.state.hands[p])}")
        if act.action_type in (ActionType.REVEAL_COLOR, ActionType.REVEAL_RANK):
            tgt = act.target_player
            m = [i for i, c in enumerate(game.state.hands[tgt]) if (c.color == act.color if act.action_type == ActionType.REVEAL_COLOR else c.rank == act.rank)]
            for a in agents:
                a.tracker.observe_color_hint(tgt, act.color, m) if act.action_type == ActionType.REVEAL_COLOR else a.tracker.observe_rank_hint(tgt, act.rank, m)
            if m:
                show_matrix(agents[tgt], tgt, m[0], game.state.fireworks)
            if hasattr(agents[tgt], "receive_clue_for_self"):
                agents[tgt].receive_clue_for_self(m, dict(game.state.fireworks))
                print(f"       {ANSI['BOLD']}PragmaticListener Queue -> {list(agents[tgt].pragmatic_play_queue)}{ANSI['RST']}")
        old_s = game.state.score
        game.step(act)
        for a in agents:
            a.observe_turn_result(p, act, None, game.state.score > old_s)
    return {"score": game.state.score, "lives": game.state.life_tokens, "clues": game.state.clue_tokens}

if __name__ == "__main__":
    r1 = trace_pair("1. DEDUCTIVE BASELINE: OuterStateAgent", OuterStateAgent)
    r2 = trace_pair("2. BIDIRECTIONAL PRAGMATIC: IntentionalAgent", IntentionalAgent)
    print(f"\nSUMMARY (8 turns): OuterState={r1} | Intentional={r2}")
