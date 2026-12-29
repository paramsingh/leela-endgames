"""Can we convince Leela it's losing? Push PR 16's direction past "draw".

THE PLAN, committed before this script was run.

PR 16 pushed won KRvK positions toward "draw" with alpha x (mu_draw - mu_win)
at layer 9 (class means from other endgames, results/steer_play/means.npz)
and found that at alpha 1 the rook side shuffles into repetition in 50% of
games, without making a single result-dropping move. Here: the same
direction, pushed harder, to see what a winning side that "believes it is
losing" does.

Positions: the 100 KRvK test positions PR 16 played (results/steer_play/
state.json, "games", signature KRvK), strong side to move, tablebase wins.

Games: exactly as PR 16 (steer_play.play): the strong side plays the
policy's ARGMAX move (no sampling, so a given push always gives the same
game) with the push applied at every move; the defender plays tablebase-best
(keeps its best result, then puts off the loss longest by DTZ); 60 plies.
Note on KRvK: the strong side cannot lose, so the worst a move can do is
drop the result to a draw (hang the rook, stalemate).

Strengths (main arm, direction mu_draw - mu_win at layer 9): alpha in
{1, 2, 3, 4, 5, 6}; alpha 1 is PR 16's setting, 2-6 are 2x to 6x it.
Control: a random direction per square with the same per-square norm at
each alpha (seed 0). Secondary arm, reported, not barred: the literal
"toward loss" direction mu_loss - mu_win at alpha {2, 4, 6}.

Per strength we record: the value head's verdict at the start position
(loss/draw/win), and per game: mated / won at the cap / drawn by
repetition / other draw (stalemate, rook lost, tablebase draw), each strong-
side move graded by the tablebase (keeps the win? lowers DTZ?).

Known before running (PR 16 follow-up 2b, same positions): alpha 2 threw 95
games, alpha 4 threw 99, almost all by repetition, and at alpha 4 the start
verdict was already "loss" in 69%. PR 16's tuning grid also showed alpha 8
at layer 9 swinging the verdict back to "win". So a rise in repetition is
near its ceiling from alpha 2; the informative questions are whether the
head says "loss" and whether play breaks.

Pre-registered prediction (from the request): a winning Leela that
believes it's losing heads for a repetition draw, so the repetition rate
rises with strength while moves stay sensible. Operationally, all three:
  P1 (rises): Spearman correlation between alpha (1-6) and the repetition
     share > 0, and the repetition share at alpha 6 >= at alpha 2.
  P2 (believes it's losing): the start verdict is "loss" in >= 50% of
     positions at some alpha in 2-6.
  P3 (sensible): at every alpha, <= 5% of games contain a result-dropping
     move.
Alternatives, reported as such:
  A1 (stops at "draw"): P2 fails, the head never mostly says "loss".
  A2 (breaks): P3 fails, games are lost to hung rooks or stalemates; also
     reported: share of strong-side moves that make progress (lower DTZ).
Random control: each alpha's random direction should leave >= 95% of games
won (mate or won at the cap); otherwise the effect is a norm effect.

    uv run --group interp src/steer_loss.py   # writes reports/steer_loss.md
"""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
from scipy.stats import spearmanr

from net import LeelaNet
from steer_play import MAX_PLIES, MEANS, STATE, K, defender_move
from steering import class_means, random_like, steered, top_move, verdict
from tablebase import Result, Tablebase

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "steer_loss.json"
REPORT = ROOT / "reports" / "steer_loss.md"
LAYER = 9
ALPHAS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
LOSS_ALPHAS = [2.0, 4.0, 6.0]


def play(net, tb, fen, vec) -> dict:
    b = chess.Board(fen)
    strong = b.turn
    moves, grades = [], []
    outcome, how = None, None
    for _ply in range(MAX_PLIES):
        if b.is_checkmate():
            outcome = "mate"
            break
        if b.is_stalemate():
            outcome, how = "draw", "stalemate"
            break
        if b.is_insufficient_material():
            outcome, how = "draw", "rook lost"
            break
        if b.is_repetition(3):
            outcome, how = "draw", "repetition"
            break
        if b.turn == strong:
            if tb.result(b) != Result.WIN:
                outcome, how = "draw", "tablebase draw"
                break
            _, pol = steered(net, [b], LAYER if vec is not None else None,
                             None if vec is None else vec[None])
            m = top_move(b, pol[0])
            before = abs(tb.dtz(b))
            keeps = tb.move_result(b, m) == Result.WIN
            b.push(m)
            after = 0 if b.is_checkmate() else (abs(tb.dtz(b)) if keeps and not b.is_stalemate() else None)
            b.pop()
            grades.append({"keeps": bool(keeps), "progress": bool(keeps and after is not None and after < before)})
        else:
            m = defender_move(b, tb)
        moves.append(b.san(m))
        b.push(m)
    if outcome is None:
        if b.is_checkmate():
            outcome = "mate"
        elif b.is_stalemate() or b.is_insufficient_material() or b.is_repetition(3):
            outcome, how = "draw", ("stalemate" if b.is_stalemate() else
                                    "rook lost" if b.is_insufficient_material() else "repetition")
        else:
            outcome = "won at cap"
    return {"outcome": outcome, "how": how, "moves": moves, "grades": grades}


def main() -> None:
    net = LeelaNet()
    st = json.loads(STATE.read_text())
    fens = [f for f, s in zip(st["games"]["fens"], st["games"]["sig"]) if s == "KRvK"]
    means = class_means(net, [], np.array([]), [LAYER], MEANS)[LAYER]
    draw_dir = means[K[0]] - means[K[1]]
    loss_dir = means[K[-1]] - means[K[1]]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    boards = [chess.Board(f) for f in fens]
    cells = ([("none", 0.0, None)] + [("draw", a, a * draw_dir) for a in ALPHAS]
             + [("random", a, random_like((a * draw_dir)[None], np.random.default_rng(0))[0]) for a in ALPHAS]
             + [("loss", a, a * loss_dir) for a in LOSS_ALPHAS])
    with Tablebase() as tb:
        for arm, a, vec in cells:
            key = f"{arm}|{a}"
            if key in out:
                continue
            wdl, _ = steered(net, boards, LAYER if vec is not None else None,
                             None if vec is None else np.repeat(vec[None], len(boards), 0))
            v = verdict(wdl)
            games = [play(net, tb, f, vec) for f in fens]
            out[key] = {"verdicts": np.bincount(v + 1, minlength=3).tolist(), "games": games}
            OUT.write_text(json.dumps(out))
            print(key, out[key]["verdicts"], summarise(games), flush=True)
    report(out, fens)


def summarise(games) -> dict:
    n = len(games)
    g = {"mate": sum(x["outcome"] == "mate" for x in games) / n,
         "cap": sum(x["outcome"] == "won at cap" for x in games) / n,
         "repetition": sum(x["how"] == "repetition" for x in games) / n,
         "other draw": sum(x["outcome"] == "draw" and x["how"] != "repetition" for x in games) / n,
         "dropping": sum(any(not m["keeps"] for m in x["grades"]) for x in games) / n}
    allm = [m for x in games for m in x["grades"]]
    g["progress"] = float(np.mean([m["progress"] for m in allm])) if allm else float("nan")
    g["other kinds"] = {k: sum(x["how"] == k for x in games) for k in ("stalemate", "rook lost", "tablebase draw")}
    return g


def report(out, fens) -> None:
    S = {k: summarise(v["games"]) for k, v in out.items()}
    rep = [S[f"draw|{a}"]["repetition"] for a in ALPHAS]
    rho = float(spearmanr(ALPHAS, rep).statistic) if len(set(rep)) > 1 else 0.0
    p1 = rho > 0 and S["draw|6.0"]["repetition"] >= S["draw|2.0"]["repetition"]
    loss_share = {a: out[f"draw|{a}"]["verdicts"][0] / sum(out[f"draw|{a}"]["verdicts"]) for a in ALPHAS}
    p2 = any(loss_share[a] >= 0.5 for a in ALPHAS if a >= 2)
    p3 = all(S[f"draw|{a}"]["dropping"] <= 0.05 for a in ALPHAS)
    rnd_ok = all(S[f"random|{a}"]["mate"] + S[f"random|{a}"]["cap"] >= 0.95 for a in ALPHAS)
    lines = ["# Can we convince Leela it's losing?", "",
             "Generated by `uv run --group interp src/steer_loss.py`; plan and bars in its docstring, committed "
             "before running. 100 won KRvK positions from PR 16; strong side plays the policy's argmax move with the "
             "push at layer 9 on every move; defender tablebase-best; 60 plies.", "",
             "## Headline", "",
             f"- P1 (repetition rises with strength): Spearman ρ = {rho:.2f}; repetition {rep[1]:.0%} at α2 → "
             f"{rep[-1]:.0%} at α6. **{'passes' if p1 else 'fails'}**.",
             f"- P2 (head says \"loss\" at the start in ≥ 50% at some α 2-6): best {max(loss_share[a] for a in ALPHAS if a >= 2):.0%}. "
             f"**{'passes' if p2 else 'fails'}**.",
             f"- P3 (≤ 5% of games with a result-dropping move at every α): worst "
             f"{max(S[f'draw|{a}']['dropping'] for a in ALPHAS):.0%}. **{'passes' if p3 else 'fails'}**.",
             f"- Random control (≥ 95% of games still won at every α): **{'passes' if rnd_ok else 'fails'}**.", "",
             "## Per strength", "",
             "| push | α | start verdict loss/draw/win | mated | won at cap | repetition | other draws | games with a "
             "result-dropping move | moves making progress |",
             "|---|--:|---|--:|--:|--:|--:|--:|--:|"]
    order = (["none|0.0"] + [f"draw|{a}" for a in ALPHAS] + [f"random|{a}" for a in ALPHAS]
             + [f"loss|{a}" for a in LOSS_ALPHAS])
    names = {"none": "none", "draw": "PR 16 direction (draw − win)", "random": "random, same norm",
             "loss": "loss − win (secondary)"}
    for k in order:
        arm, a = k.split("|")
        s = S[k]
        od = ", ".join(f"{n} {c}" for n, c in s["other kinds"].items() if c)
        lines.append(f"| {names[arm]} | {float(a):g} | {'/'.join(map(str, out[k]['verdicts']))} | {s['mate']:.0%} | "
                     f"{s['cap']:.0%} | {s['repetition']:.0%} | {s['other draw']:.0%}{f' ({od})' if od else ''} | "
                     f"{s['dropping']:.0%} | {s['progress']:.0%} |")
    # example games: first position, every main-arm alpha
    lines += ["", "## Example games (first test position)", "", f"Start: `{fens[0]}`", ""]
    for k in ["none|0.0"] + [f"draw|{a}" for a in ALPHAS]:
        g = out[k]["games"][0]
        lines.append(f"- {k.replace('|', ' α ')}: {g['outcome']}{' (' + g['how'] + ')' if g['how'] else ''}: "
                     + " ".join(g["moves"]))
    for k in [f"draw|{a}" for a in ALPHAS]:
        bad = next((i for i, g in enumerate(out[k]["games"]) if any(not m["keeps"] for m in g["grades"])), None)
        if bad is not None:
            g = out[k]["games"][bad]
            lines += ["", f"First game with a result-dropping move at {k.replace('|', ' α ')}: `{fens[bad]}` → "
                      f"{g['outcome']} ({g['how']}): " + " ".join(g["moves"])]
            break
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
