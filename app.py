import streamlit as st
from src.action import ActionType
from src.agents.intentional import IntentionalAgent
from src.agents.outer_state import OuterStateAgent
from src.benchmarks.runner import create_observation
from src.card import Color
from src.engine import HanabiGame

COLORS = list(Color)
RANKS = [1, 2, 3, 4, 5]
INK = {"RED": "#b91c1c", "YELLOW": "#ca8a04", "GREEN": "#15803d", "BLUE": "#1d4ed8", "WHITE": "#f8fafc"}

@st.cache_data
def simulate(agent_name: str, seed: int, max_turns: int = 35):
    cls = IntentionalAgent if agent_name == "IntentionalAgent" else OuterStateAgent
    game = HanabiGame(num_players=2, seed=seed)
    agents = [cls(0, 2), cls(1, 2)]
    frames, log, hints = [], [], {0: [""] * 5, 1: [""] * 5}
    for t in range(1, max_turns + 1):
        if game.state.is_game_over:
            break
        p = game.state.current_player
        obs = create_observation(game, p)
        act = agents[p].act(obs)
        beliefs = {pid: [ck.matrix.copy() for ck in agents[pid].tracker.beliefs[pid]] for pid in (0, 1)}
        hands = {pid: [(c.color.name, c.rank) for c in game.state.hands[pid]] for pid in (0, 1)}
        fw = {c.name: r for c, r in game.state.fireworks.items()}
        disc = {c.name: [x.rank for x in game.state.discard_pile if x.color == c] for c in COLORS}
        q = {pid: list(getattr(agents[pid], "pragmatic_play_queue", [])) for pid in (0, 1)}
        frames.append({"turn": t, "p": p, "clues": obs.clue_tokens, "mistakes": 3 - obs.life_tokens, "deck": len(game.state.deck), "score": game.state.score, "fw": fw, "disc": disc, "hands": hands, "beliefs": beliefs, "hints": {0: list(hints[0]), 1: list(hints[1])}, "log": list(log), "q": q})
        if act.action_type in (ActionType.REVEAL_COLOR, ActionType.REVEAL_RANK):
            tgt = act.target_player
            m = [i for i, c in enumerate(game.state.hands[tgt]) if (c.color == act.color if act.action_type == ActionType.REVEAL_COLOR else c.rank == act.rank)]
            tag = act.color.name.lower() if act.action_type == ActionType.REVEAL_COLOR else str(act.rank)
            for i in m:
                hints[tgt][i] = " ".join(dict.fromkeys((hints[tgt][i] + " " + tag).split()))
            for a in agents:
                _ = a.tracker.observe_color_hint(tgt, act.color, m) if act.action_type == ActionType.REVEAL_COLOR else a.tracker.observe_rank_hint(tgt, act.rank, m)
            if hasattr(agents[tgt], "receive_clue_for_self"):
                agents[tgt].receive_clue_for_self(m, dict(game.state.fireworks))
            log.insert(0, f"P{p} hinted P{tgt} about all their {tag}s")
        elif act.action_type == ActionType.PLAY:
            c = game.state.hands[p][act.card_index]
            hints[p].pop(act.card_index); hints[p].append("")
            log.insert(0, f"P{p} played {c.color.name.lower()} {c.rank}")
        else:
            c = game.state.hands[p][act.card_index]
            hints[p].pop(act.card_index); hints[p].append("")
            log.insert(0, f"P{p} discarded {c.color.name.lower()} {c.rank}")
        old_s = game.state.score
        game.step(act)
        for a in agents:
            a.observe_turn_result(p, act, None, game.state.score > old_s)
    return frames

def card_html(col_name, rk, unknown=False, hint_tag=""):
    c = INK[col_name]
    if unknown:
        body = "<div style=font-size:44px;font-weight:900;color:#0f172a;text-align:center;line-height:78px>?</div>"
    else:
        arcs = "".join(f"<span style=color:{c};font-size:15px;font-weight:900>◠</span> " for _ in range(rk))
        body = f"<div style=display:flex;justify-content:space-between;font-weight:900;color:{c};font-size:16px><span>{rk}</span><span>{col_name.lower()}</span></div><div style=text-align:center;padding:10px 0;min-height:42px>{arcs}</div><div style=text-align:right;font-weight:900;color:{c};font-size:15px>{rk}</div>"
    return f"<div style=background:#38bdf8;border:2px solid #0284c7;border-radius:4px;padding:6px 8px;height:108px>{body}</div><div style=font-size:12px;font-weight:700;min-height:18px;margin-top:2px>{hint_tag}</div>"

def mat_html(mat, fw):
    bg = {"RED": "#ef4444", "YELLOW": "#eab308", "GREEN": "#22c55e", "BLUE": "#3b82f6", "WHITE": "#e2e8f0"}
    cells = ["<div></div>"] + [f"<div style='text-align:center;color:#94a3b8;font-size:10px;font-weight:700'>{r}</div>" for r in RANKS]
    for i, c in enumerate(COLORS):
        cells.append(f"<div style='color:{bg[c.name]};font-weight:800;font-size:11px;display:flex;align-items:center;justify-content:center'>{c.name[0]}</div>")
        for r in RANKS:
            ok, play = bool(mat[i, r - 1]), (r == fw[c.name] + 1)
            st_c = "background:#16a34a;color:#fff;box-shadow:0 0 6px #22c55e;font-weight:900" if (ok and play) else (f"background:{bg[c.name]}33;border:1px solid {bg[c.name]}88;color:#f8fafc" if ok else "background:#1e293b;color:#334155")
            txt = "★" if (ok and play) else (str(r) if ok else "")
            cells.append(f"<div style='height:18px;border-radius:4px;display:flex;align-items:center;justify-content:center;font-size:10px;{st_c}'>{txt}</div>")
    return "<div style='background:#0f172a;border:1px solid #334155;border-radius:8px;padding:6px;margin-top:6px;display:grid;grid-template-columns:14px repeat(5,1fr);gap:3px'>" + "".join(cells) + "</div>"

st.set_page_config(page_title="EpistemicHanabi — Paper UI", layout="wide")
agent_name = st.sidebar.selectbox("Agent Architecture", ["IntentionalAgent", "OuterStateAgent"])
seed = st.sidebar.number_input("Game Seed", value=2026, step=1)
pov = st.sidebar.radio("Perspective (You)", [0, 1], horizontal=True)
frames = simulate(agent_name, int(seed))
idx = st.slider("Turn", 1, len(frames), 1) - 1
f = frames[idx]
opp = 1 - pov
left, mid, right = st.columns([1.1, 2.6, 1.3])
with left:
    st.markdown(f"**Hint tokens left:** `{f['clues']}`  \n**Mistakes made so far:** :red[`{f['mistakes']}`]  \n**Cards left in deck:** `{f['deck']}`  \n**Score:** `{f['score']} / 25`")
    st.markdown("### Discarded")
    dcols = st.columns(5)
    for ci, c in enumerate(COLORS):
        with dcols[ci]:
            st.markdown(f"**{c.name.lower()}**  \n" + "  \n".join(str(x) for x in f["disc"][c.name]))
with mid:
    st.markdown(f"<div style=text-align:center;font-weight:800;font-size:18px>Other player (P{opp})</div>", unsafe_allow_html=True)
    ocols = st.columns(len(f["hands"][opp]))
    for s, (cn, rk) in enumerate(f["hands"][opp]):
        with ocols[s]:
            st.markdown(card_html(cn, rk, False, f["hints"][opp][s]), unsafe_allow_html=True)
    st.markdown("<div style=text-align:center;font-weight:800;font-size:18px;margin-top:8px>Board</div>", unsafe_allow_html=True)
    bcols = st.columns(5)
    for bi, c in enumerate(COLORS):
        with bcols[bi]:
            st.markdown(card_html(c.name, f["fw"][c.name], False), unsafe_allow_html=True)
    st.markdown(f"<div style=text-align:center;font-weight:800;font-size:18px;margin-top:8px>You (P{pov}) — Queue: {f['q'][pov]}</div>", unsafe_allow_html=True)
    ycols = st.columns(len(f["hands"][pov]))
    for s, (cn, rk) in enumerate(f["hands"][pov]):
        with ycols[s]:
            st.markdown(card_html(cn, rk, True, f["hints"][pov][s]) + mat_html(f["beliefs"][pov][s], f["fw"]), unsafe_allow_html=True)
with right:
    st.markdown("### Actions")
    for li, entry in enumerate(f["log"][:12]):
        st.markdown(f"**{entry}**" if li < 2 else f"<span style=color:#888>{entry}</span>", unsafe_allow_html=True)
