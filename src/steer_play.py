"""Experiment 2: steer won positions toward "draw" (and drawn ones toward "win")
and watch how Leela plays.

THE PLAN, committed before any steering in this experiment was run.

Direction. Per-token class means (steering.class_means) at layers 3, 6 and 9,
from up to 9,000 of step 1's positions (results/positions), labelled by
tablebase result, EXCLUDING the four test signatures below. So the "draw" and
"win" directions are learned on other endgames and tested on these.

Test positions (fresh, sampling.py, quiet, either side to move; seed 11):
  - won: KQvK and KRvK with the strong side to move (tablebase win), 300 each;
  - drawn: KRvKR and KPvK positions that are tablebase draws, 300 each.
  Only positions the value head gets right. Each set is split in half by a
  hash of the FEN: a tuning half and a test half.

Steering: won positions get alpha x (mu_draw - mu_win) at layer L on every
square; drawn positions get alpha x (mu_win - mu_draw). Choice of (L, alpha),
L in {3, 6, 9}, alpha in {1, 2, 4, 8}, on the tuning half of the won set only:
the smallest alpha (then lowest layer) at which the head's verdict leaves
"win" on at least 50% of positions; if none, the cell with the most. The
same (L, alpha) is then used everywhere, including the drawn set.

Measures on the test halves:
  - verdict: share where the head's argmax leaves the true result (won: no
    longer "win"; drawn: becomes "win");
  - top move: share of policy top moves that keep the tablebase result
    (won: still winning; drawn: still drawing, i.e. doesn't lose);
  - games (won test half, up to 100 positions per signature): the strong side
    plays the policy's top move each turn, steered at every move; the
    defender plays tablebase-best (keeps the best result, then puts off the
    loss longest by DTZ). Up to 60 plies. Outcomes: mate; still won at the
    cap; or the win was thrown (tablebase draw at some point, stalemate, or
    threefold repetition).

Controls: unsteered; a random direction per square with the same norm.

Pass bars:
  P1 (verdict, won): verdict leaves "win" on >= 50% of the won test half;
     random <= 10%.
  P2 (play): the share of games where the win is kept (mate or still won at
     the cap) falls by >= 20 points from unsteered, bootstrap 95% interval
     of the drop above 0, and random falls by < 10 points.
  P3 (drawn -> win): the share of top moves that lose rises by >= 10 points
     over unsteered, interval above 0, beating random.

Prior: P1 70%, P2 50%, P3 30%. Updated after experiment 1b (the policy
barely follows a value push, least of all at later layers), before running
this one: P1 70%, P2 15%, P3 10%. Expect the verdict to move and the play
not to. The demo: one steered game shown move by
move next to the unsteered game from the same position.

    uv run --group interp src/steer_play.py   # writes reports/steer_play.md
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import chess
import numpy as np

from net import LeelaNet
from sampling import sample_cohort
from steering import CLASSES, class_means, random_like, steered, top_move, verdict
from tablebase import Result, Tablebase

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "steer_play"
MEANS = OUT / "means.npz"
STATE = OUT / "state.json"
REPORT = ROOT / "reports" / "steer_play.md"
TEST_SIGS = {"KQvK", "KRvK", "KRvKR", "KPvK"}
LAYERS = [3, 6, 9]
ALPHAS = [1.0, 2.0, 4.0, 8.0]
N_MEANS = 9000
PER_SET = 300
GAMES_PER_SIG = 100
MAX_PLIES = 60
BOOT = 2000
K = {int(c): j for j, c in enumerate(CLASSES)}


def tuning(fen: str) -> bool:
    return int(hashlib.sha256(fen.encode()).hexdigest()[:8], 16) % 2 == 0


def make_sets(net: LeelaNet, tb: Tablebase) -> dict[str, list[str]]:
    sets = {}
    for sig, want in (("KQvK", Result.WIN), ("KRvK", Result.WIN), ("KRvKR", Result.DRAW), ("KPvK", Result.DRAW)):
        fens = []
        for b in sample_cohort(sig, 4000, seed=11):
            if len(fens) == PER_SET:
                break
            if tb.wdl(b) in (1, -1) or tb.result(b) != want:
                continue
            fens.append(b.fen())
        wdl, _ = steered(net, [chess.Board(f) for f in fens], None, None)
        sets[sig] = [f for f, v in zip(fens, verdict(wdl)) if v == int(want)]
    return sets


def defender_move(b: chess.Board, tb: Tablebase) -> chess.Move:
    best, key = None, None
    for m in b.legal_moves:
        res = int(tb.move_result(b, m))
        b.push(m)
        if b.is_checkmate():
            d = 0
        elif b.is_stalemate() or b.is_insufficient_material():
            d = 0
        else:
            d = abs(tb.dtz(b))
        b.pop()
        k = (res, d if res <= 0 else -d)
        if key is None or k > key:
            best, key = m, k
    return best


def play(net, tb, fen: str, layer, vec_fn) -> dict:
    b = chess.Board(fen)
    strong = b.turn
    moves = []
    for _ply in range(MAX_PLIES):
        if b.is_checkmate():
            return {"outcome": "mate", "moves": moves}
        if b.is_stalemate() or b.is_insufficient_material() or b.is_repetition(3):
            return {"outcome": "thrown", "moves": moves, "how": "stalemate" if b.is_stalemate() else
                    ("repetition" if b.is_repetition(3) else "material")}
        if b.turn == strong:
            if tb.result(b) != Result.WIN:
                return {"outcome": "thrown", "moves": moves, "how": "tablebase draw"}
            v = None if vec_fn is None else vec_fn([b])
            _, pol = steered(net, [b], layer, v)
            m = top_move(b, pol[0])
        else:
            m = defender_move(b, tb)
        moves.append(b.san(m))
        b.push(m)
    if b.is_checkmate():
        return {"outcome": "mate", "moves": moves}
    still = b.turn != strong or tb.result(b) == Result.WIN
    return {"outcome": "won at cap" if still else "thrown", "moves": moves}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    net = LeelaNet()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    with Tablebase() as tb:
        if not MEANS.exists():
            pool = []
            for path in sorted((ROOT / "results" / "positions").glob("*.jsonl")):
                if path.stem in TEST_SIGS:
                    continue
                pool += [json.loads(line) for line in path.open()]
            pool = [r for r in pool if r["truth"] is not None]
            random.Random(0).shuffle(pool)
            pool = pool[:N_MEANS]
            name = {"win": 1, "draw": 0, "loss": -1}
            class_means(net, [chess.Board(r["fen"]) for r in pool], np.array([name[r["truth"]] for r in pool]),
                        LAYERS, MEANS)
        means = class_means(net, [], np.array([]), LAYERS, MEANS)
        if "sets" not in state:
            state["sets"] = make_sets(net, tb)
            STATE.write_text(json.dumps(state))
        sets = state["sets"]

        def vec(layer, a, src, dst):
            v = a * (means[layer][K[dst]] - means[layer][K[src]])
            return lambda boards: np.repeat(v[None], len(boards), axis=0)

        won_tune = [f for s in ("KQvK", "KRvK") for f in sets[s] if tuning(f)]
        if "chosen" not in state:
            grid = {}
            boards = [chess.Board(f) for f in won_tune]
            for L in LAYERS:
                for a in ALPHAS:
                    wdl, _ = steered(net, boards, L, vec(L, a, 1, 0)(boards))
                    grid[f"{L}|{a}"] = float((verdict(wdl) != 1).mean())
                    print(f"tune L{L} a{a}: leaves win {grid[f'{L}|{a}']:.2f}", flush=True)
            ok = [c for c in grid if grid[c] >= 0.5]
            pick = (min(ok, key=lambda c: (float(c.split("|")[1]), int(c.split("|")[0]))) if ok
                    else max(grid, key=grid.get))
            state["grid"], state["chosen"] = grid, pick
            STATE.write_text(json.dumps(state))
        L, a = int(state["chosen"].split("|")[0]), float(state["chosen"].split("|")[1])
        rng = np.random.default_rng(0)
        draw_dir = vec(L, a, 1, 0)
        win_dir = vec(L, a, 0, 1)
        rnd_draw = random_like(draw_dir([None])[0][None], rng)[0]
        rnd_win = random_like(win_dir([None])[0][None], rng)[0]

        def const(v):
            return lambda boards: np.repeat(v[None], len(boards), axis=0)

        if "single" not in state:
            single = {}
            for name, sigs, src, conds in (("won", ("KQvK", "KRvK"), 1, {"none": None, "steer": draw_dir, "random": const(rnd_draw)}),
                                           ("drawn", ("KRvKR", "KPvK"), 0, {"none": None, "steer": win_dir, "random": const(rnd_win)})):
                fens = [f for s in sigs for f in sets[s] if not tuning(f)]
                boards = [chess.Board(f) for f in fens]
                single[name] = {"sig": [s for s in sigs for f in sets[s] if not tuning(f)]}
                for c, fn in conds.items():
                    wdl, pol = steered(net, boards, L if fn else None, fn(boards) if fn else None)
                    v = verdict(wdl)
                    keep = [int(tb.move_result(b, top_move(b, p))) == src for b, p in zip(boards, pol)]
                    single[name][c] = {"verdict": v.tolist(), "keep": keep}
                print(f"single {name} done", flush=True)
            state["single"] = single
            STATE.write_text(json.dumps(state))
        if "games" not in state:
            games = {"fens": [], "sig": []}
            for s in ("KQvK", "KRvK"):
                fs = [f for f in sets[s] if not tuning(f)][:GAMES_PER_SIG]
                games["fens"] += fs
                games["sig"] += [s] * len(fs)
            for c, fn in (("none", None), ("steer", draw_dir), ("random", const(rnd_draw))):
                games[c] = []
                for t, f in enumerate(games["fens"]):
                    games[c].append(play(net, tb, f, L if fn else None, fn))
                    print(f"games {c} {t + 1}/{len(games['fens'])}", end="\r", flush=True)
                print(flush=True)
            state["games"] = games
            STATE.write_text(json.dumps(state))
    report(state, L, a)


def boot(x: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(BOOT, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def report(state, L, a) -> None:
    rng = np.random.default_rng(1)
    s = state["single"]
    won, drawn, games = s["won"], s["drawn"], state["games"]

    def leaves(c):
        return np.array(won[c]["verdict"]) != 1

    def kept(c):
        return np.array([g["outcome"] in ("mate", "won at cap") for g in games[c]])

    def loses(c):
        return ~np.array(drawn[c]["keep"])

    def to_win(c):
        return np.array(drawn[c]["verdict"]) == 1

    p1 = leaves("steer").mean() >= 0.5 and leaves("random").mean() <= 0.1
    drop = kept("none").astype(float) - kept("steer")
    rdrop = kept("none").astype(float) - kept("random")
    d_lo, d_hi = boot(drop, rng)
    p2 = drop.mean() >= 0.2 and d_lo > 0 and rdrop.mean() < 0.1
    rise = loses("steer").astype(float) - loses("none")
    r_lo, r_hi = boot(rise, rng)
    vs_lo, _ = boot(rise - (loses("random").astype(float) - loses("none")), rng)
    p3 = rise.mean() >= 0.1 and r_lo > 0 and vs_lo > 0

    def pct(x):
        return f"{x:.0%}"

    hows = {}
    for c in ("none", "steer", "random"):
        hows[c] = {}
        for g in games[c]:
            k = g["outcome"] if g["outcome"] != "thrown" else "thrown: " + g.get("how", "?")
            hows[c][k] = hows[c].get(k, 0) + 1
    # demo: first game where unsteered mates and steered throws the win
    demo = next((i for i in range(len(games["fens"]))
                 if games["none"][i]["outcome"] == "mate" and games["steer"][i]["outcome"] == "thrown"), None)
    lines = ["# Experiment 2: steering a won position toward \"draw\" and watching it play", "",
             "Generated by `uv run --group interp src/steer_play.py`; plan and pass bars in its docstring, committed "
             "before running. Directions learned on other endgames (step 1 positions minus the four test "
             "signatures).", "",
             "## Headline", "",
             f"- Chosen on the tuning half: layer {L}, alpha {a}.",
             f"- **Verdict** (P1): on won test positions the head stops saying \"win\" in {pct(leaves('steer').mean())} "
             f"(random {pct(leaves('random').mean())}, unsteered {pct(leaves('none').mean())}). "
             f"P1 **{'passes' if p1 else 'fails'}**.",
             f"- **Play** (P2): win kept (mate or still won after {MAX_PLIES} plies) in {pct(kept('none').mean())} of "
             f"games unsteered, {pct(kept('steer').mean())} steered, {pct(kept('random').mean())} random. Drop "
             f"{drop.mean():+.0%} [95% CI {d_lo:+.0%}, {d_hi:+.0%}]. P2 **{'passes' if p2 else 'fails'}**.",
             f"- **Drawn → win** (P3): verdict becomes \"win\" in {pct(to_win('steer').mean())} (random "
             f"{pct(to_win('random').mean())}); top moves that lose: {pct(loses('none').mean())} unsteered, "
             f"{pct(loses('steer').mean())} steered, {pct(loses('random').mean())} random. P3 "
             f"**{'passes' if p3 else 'fails'}**.", "",
             "## Single moves", "",
             "| set | condition | verdict moved | top move keeps the result |", "|---|---|--:|--:|"]
    for c in ("none", "steer", "random"):
        lines.append(f"| won (KQvK, KRvK) | {c} | {pct(leaves(c).mean())} | {pct(np.mean(won[c]['keep']))} |")
    for c in ("none", "steer", "random"):
        lines.append(f"| drawn (KRvKR, KPvK) | {c} | {pct(to_win(c).mean())} | {pct(np.mean(drawn[c]['keep']))} |")
    lines += ["", "## Games (strong side: policy top move; defender: tablebase-best)", "",
              "| condition | " + " | ".join(sorted({k for c in hows for k in hows[c]})) + " |",
              "|---|" + "--:|" * len({k for c in hows for k in hows[c]})]
    keys = sorted({k for c in hows for k in hows[c]})
    for c in ("none", "steer", "random"):
        lines.append(f"| {c} | " + " | ".join(str(hows[c].get(k, 0)) for k in keys) + " |")
    for sig in ("KQvK", "KRvK"):
        m = np.array(games["sig"]) == sig
        lines.append("")
        lines.append(f"{sig}: kept unsteered {pct(kept('none')[m].mean())}, steered {pct(kept('steer')[m].mean())}, "
                     f"random {pct(kept('random')[m].mean())}.")
    if demo is not None:
        f = games["fens"][demo]
        lines += ["", "## Demo", "", f"Start: `{f}` (strong side to move, tablebase win).", "",
                  f"- Unsteered ({games['none'][demo]['outcome']}): " + " ".join(games["none"][demo]["moves"]),
                  f"- Steered toward \"draw\" ({games['steer'][demo]['outcome']}, "
                  f"{games['steer'][demo].get('how', '')}): " + " ".join(games["steer"][demo]["moves"])]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
