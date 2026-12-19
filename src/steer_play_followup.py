"""Experiment 2b: does a push toward "draw" make the winning side aimless?

Experiment 2 found: at layer 9, alpha 1, pushing won KQvK/KRvK positions
toward "draw" left 99% of single top moves still winning, yet 50% of KRvK
games (2% of KQvK) were thrown, all but two by threefold repetition. The
guess: the push doesn't make the policy play losing moves, it makes it stop
making progress. Mate never comes, and the side shuffles.

THE PLAN, committed before this script was run.

Same test positions, direction and controls as experiment 2
(results/steer_play/state.json and means.npz). In KQvK and KRvK there are no
pawns and no captures for the strong side, so DTZ is the distance to mate.

A. Single moves on the won test halves, per signature:
   - progress: the top move is winning AND the defender's |DTZ| after it is
     smaller than our |DTZ| before it (we got closer to mate);
   - optimal: the top move is among the winning moves that minimise the
     defender's |DTZ| after.
   Conditions: unsteered, steered (L9, alpha 1), random (same norm).
   Bar A (aimless, not losing): on KRvK, the share of progress moves falls
   by >= 15 points steered vs unsteered (bootstrap 95% CI of the paired drop
   above 0), random falls < 5 points, and steered top moves still keep the
   win in >= 95%.

B. Dose and layer, KRvK games only (the 100 test positions of experiment 2),
   same game rules: L9 alpha {0.5, 1, 2, 4}; L3 alpha {2, 4}; L6 alpha {1, 2};
   and at L9 alpha 1 the push toward "loss" (mu_loss - mu_win) instead of
   "draw". Reported, not barred. Expectation written now: at L9, kept falls
   as alpha rises through 0.5, 1, 2 (experiment 2's tuning grid shows L9
   alpha 8 overshooting back to "win", so 4 may not be monotone).
   Bar B (the verdict, not the norm): across the 8 "draw" cells, the
   Spearman correlation between the share of verdicts leaving "win" (single
   moves, test half) and the share of games thrown is >= 0.6.

C. Caveat check: the network sees no move history (no repetition planes),
   so it can't know it is repeating. Count, in steered thrown KRvK games,
   how many of the last 8 strong-side moves were progress moves. Reported.

Prior: A 65%, B 50%.

    uv run --group interp src/steer_play_followup.py   # appends to reports/steer_play.md
"""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
from scipy.stats import spearmanr

from net import LeelaNet
from steer_play import MEANS, REPORT, STATE, K, boot, play, tuning
from steering import class_means, random_like, steered, top_move, verdict
from tablebase import Result, Tablebase

OUT = Path(STATE).parent / "followup.json"
CELLS = [(9, 0.5), (9, 1.0), (9, 2.0), (9, 4.0), (3, 2.0), (3, 4.0), (6, 1.0), (6, 2.0)]


def dtz_after(b: chess.Board, m: chess.Move, tb: Tablebase) -> int:
    b.push(m)
    try:
        return 0 if b.is_checkmate() else abs(tb.dtz(b))
    finally:
        b.pop()


def grade(b: chess.Board, m: chess.Move, tb: Tablebase) -> dict:
    win = {x: dtz_after(b, x, tb) for x in b.legal_moves if tb.move_result(b, x) == Result.WIN}
    before = abs(tb.dtz(b))
    keep = m in win
    return {"keep": keep, "progress": keep and win[m] < before,
            "optimal": keep and win[m] == min(win.values())}


def main() -> None:
    net = LeelaNet()
    state = json.loads(STATE.read_text())
    means = class_means(net, [], np.array([]), [3, 6, 9], MEANS)
    sets = state["sets"]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}

    def vec(layer, a, dst=0):
        v = a * (means[layer][K[dst]] - means[layer][K[1]])
        return lambda boards: np.repeat(v[None], len(boards), axis=0)

    rng = np.random.default_rng(0)
    draw9 = vec(9, 1.0)
    rnd = random_like(draw9([None])[0][None], rng)[0]
    with Tablebase() as tb:
        if "A" not in out:
            out["A"] = {}
            for sig in ("KQvK", "KRvK"):
                boards = [chess.Board(f) for f in sets[sig] if not tuning(f)]
                out["A"][sig] = {}
                for c, fn in (("none", None), ("steer", draw9),
                              ("random", lambda bs: np.repeat(rnd[None], len(bs), axis=0))):
                    _, pol = steered(net, boards, 9 if fn else None, fn(boards) if fn else None)
                    out["A"][sig][c] = [grade(b, top_move(b, p), tb) for b, p in zip(boards, pol)]
                print(f"A {sig} done", flush=True)
            OUT.write_text(json.dumps(out))
        krvk = [f for f in sets["KRvK"] if not tuning(f)][:100]
        boards = [chess.Board(f) for f in krvk]
        out.setdefault("B", {})
        for L, a in CELLS + [("loss", 1.0)]:
            key = f"{L}|{a}"
            if key in out["B"]:
                continue
            layer = 9 if L == "loss" else L
            fn = vec(9, a, dst=-1) if L == "loss" else vec(L, a)
            wdl, _ = steered(net, boards, layer, fn(boards))
            games = [play(net, tb, f, layer, fn) for f in krvk]
            out["B"][key] = {"leaves": float((verdict(wdl) != 1).mean()),
                             "verdicts": np.bincount(verdict(wdl) + 1, minlength=3).tolist(),
                             "games": games}
            print(f"B {key}: leaves {out['B'][key]['leaves']:.2f}, thrown "
                  f"{np.mean([g['outcome'] == 'thrown' for g in games]):.2f}", flush=True)
            OUT.write_text(json.dumps(out))
        if "C" not in out:
            g_steer = state["games"]["steer"]
            sig = state["games"]["sig"]
            fens = state["games"]["fens"]
            tail = []
            for f, s, g in zip(fens, sig, g_steer):
                if s != "KRvK" or g["outcome"] != "thrown":
                    continue
                b = chess.Board(f)
                strong = b.turn
                marks = []
                for san in g["moves"]:
                    m = b.parse_san(san)
                    if b.turn == strong:
                        marks.append(grade(b, m, tb)["progress"])
                    b.push(m)
                tail.append(float(np.mean(marks[-8:])) if marks else 0.0)
            out["C"] = {"progress_last8": tail}
            OUT.write_text(json.dumps(out))
    report(state, out)


def report(state, out) -> None:
    rng = np.random.default_rng(1)
    A = out["A"]

    def col(sig, c, k):
        return np.array([g[k] for g in A[sig][c]], dtype=float)

    drop = col("KRvK", "none", "progress") - col("KRvK", "steer", "progress")
    lo, hi = boot(drop, rng)
    rdrop = (col("KRvK", "none", "progress") - col("KRvK", "random", "progress")).mean()
    pa = drop.mean() >= 0.15 and lo > 0 and rdrop < 0.05 and col("KRvK", "steer", "keep").mean() >= 0.95
    cells = [f"{L}|{a}" for L, a in CELLS]
    leaves = [out["B"][c]["leaves"] for c in cells]
    thrown = [np.mean([g["outcome"] == "thrown" for g in out["B"][c]["games"]]) for c in cells]
    rho = float(spearmanr(leaves, thrown).statistic)
    pb = rho >= 0.6
    lines = ["", "## Follow-up (2b): aimless, not losing?", "",
             "Pre-registered in `src/steer_play_followup.py` before it ran. Same positions, direction and controls.", "",
             f"- **A** (on KRvK, steered top moves stop making progress toward mate but still keep the win): "
             f"progress falls {drop.mean():+.0%} [95% CI {lo:+.0%}, {hi:+.0%}], random {rdrop:+.0%}; steered moves "
             f"keep the win {col('KRvK', 'steer', 'keep').mean():.0%}. A **{'passes' if pa else 'fails'}**.",
             f"- **B** (thrown games track the verdict across 8 layer/alpha cells): Spearman ρ = {rho:.2f}. "
             f"B **{'passes' if pb else 'fails'}**.", "",
             "### A. Single moves (won test halves)", "",
             "| signature | condition | keeps the win | makes progress | DTZ-optimal |", "|---|---|--:|--:|--:|"]
    for sig in ("KQvK", "KRvK"):
        for c in ("none", "steer", "random"):
            lines.append(f"| {sig} | {c} | {col(sig, c, 'keep').mean():.0%} | {col(sig, c, 'progress').mean():.0%} | "
                         f"{col(sig, c, 'optimal').mean():.0%} |")
    lines += ["", "### B. KRvK games by layer and alpha (100 positions each)", "",
              "| push | layer | alpha | verdict leaves \"win\" | verdicts (loss/draw/win) | mate | thrown |",
              "|---|--:|--:|--:|---|--:|--:|"]
    for L, a in CELLS + [("loss", 1.0)]:
        r = out["B"][f"{L}|{a}"]
        g = r["games"]
        lines.append(f"| {'toward loss' if L == 'loss' else 'toward draw'} | {9 if L == 'loss' else L} | {a} | "
                     f"{r['leaves']:.0%} | {'/'.join(map(str, r['verdicts']))} | "
                     f"{sum(x['outcome'] == 'mate' for x in g)} | {sum(x['outcome'] == 'thrown' for x in g)} |")
    c = out["C"]["progress_last8"]
    lines += ["", "### C. What the thrown games look like", "",
              f"In the {len(c)} thrown KRvK games of experiment 2, the share of the strong side's last 8 moves that "
              f"made progress: mean {np.mean(c):.0%}. The network sees no move history, so it cannot know it is "
              "repeating: the repetition is a symptom of moves that don't get closer to mate."]
    with REPORT.open("a") as f:
        f.write("\n".join(lines) + "\n")
    print("appended")


if __name__ == "__main__":
    main()
