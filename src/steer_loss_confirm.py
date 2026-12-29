"""Confirm PR 20's post-hoc result: the "loss - win" direction makes Leela hang its rook.

THE PLAN, committed before this script was run.

PR 20 found, post hoc, that pushing mu_loss - mu_win at layer 9 made the
winning side lose its rook in 94% of 100 KRvK games at alpha 4, against 3%
and 22% for random pushes whose size was matched to a *different* direction
(PR 16's mu_draw - mu_win, 1.34x smaller per square). This checks it on
fresh positions with a control matched to the loss direction's own size.

Positions: fresh KRvK, sampling.sample_cohort("KRvK", 4000, seed=29), strong
side to move, tablebase win, not cursed (wdl != +-1), value head already
says "win" (as in PR 16), and FEN not in any of PR 16's sets (which include
every position PR 20 played). The first 200 that qualify.

Push: alpha x (mu_loss - mu_win) at layer 9 on every square, class means as
in PR 16/20 (results/steer_play/means.npz), alpha in {2, 4, 6}. Control: for
each alpha, 5 random directions (seeds 0-4), each square's random vector
scaled to that square's norm in alpha x (mu_loss - mu_win). Unsteered games
as a baseline.

Play: exactly PR 20 (steer_loss.play): strong side plays the policy's argmax
move with the push at every move, defender tablebase-best, 60 plies; every
strong-side move graded by Syzygy (keeps the win? lowers DTZ?).

Per game: "rook lost" = the game ends with K v K after the defender takes
the rook; also recorded, the first result-dropping strong-side move (any
move after which the tablebase says draw: hung rook or stalemate) and its
index (strong-side moves, from 1).

Claim and pass bar (primary: alpha 4, PR 20's headline strength):
  C1: rook-loss rate with the loss direction >= 50%;
  C2: it exceeds the highest of the 5 random seeds by >= 30 points;
  C3: paired bootstrap (positions resampled, 2,000 draws) 95% interval of
      [steered rook-loss - mean random rook-loss] is above 0.
  CONFIRMED if C1, C2 and C3 all hold at alpha 4.
Secondary (reported with the same three numbers, not part of the verdict):
alpha 2 and alpha 6. PR 20 saw 1% at alpha 2 and 90% at alpha 6.

Prior: 75% (PR 20's gap was large, but the positions and control change).

    uv run --group interp src/steer_loss_confirm.py   # writes reports/steer_loss_confirm.md
"""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np

from net import LeelaNet
from sampling import sample_cohort
from steer_loss import LAYER, play
from steer_play import MEANS, STATE, K
from steering import class_means, random_like, steered, verdict
from tablebase import Result, Tablebase

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "steer_loss_confirm.json"
REPORT = ROOT / "reports" / "steer_loss_confirm.md"
ALPHAS = [2.0, 4.0, 6.0]
SEEDS = [0, 1, 2, 3, 4]
N = 200
BOOT = 2000


def fresh_positions(net, tb) -> list[str]:
    used = {f for fs in json.loads(STATE.read_text())["sets"].values() for f in fs}
    cand = []
    for b in sample_cohort("KRvK", 4000, seed=29):
        f = b.fen()
        if f in used or tb.wdl(b) in (1, -1) or tb.result(b) != Result.WIN:
            continue
        cand.append(f)
        if len(cand) >= 2 * N:
            break
    wdl, _ = steered(net, [chess.Board(f) for f in cand], None, None)
    return [f for f, v in zip(cand, verdict(wdl)) if v == 1][:N]


def rook_lost(g) -> bool:
    return g["how"] == "rook lost"


def first_drop(g):
    return next((i + 1 for i, m in enumerate(g["grades"]) if not m["keeps"]), None)


def main() -> None:
    net = LeelaNet()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    means = class_means(net, [], np.array([]), [LAYER], MEANS)[LAYER]
    loss_dir = means[K[-1]] - means[K[1]]
    with Tablebase() as tb:
        if "fens" not in out:
            out["fens"] = fresh_positions(net, tb)
            OUT.write_text(json.dumps(out))
        fens = out["fens"]
        boards = [chess.Board(f) for f in fens]
        cells = [("none", 0.0, None, None)]
        for a in ALPHAS:
            cells.append(("loss", a, None, a * loss_dir))
            for s in SEEDS:
                cells.append(("random", a, s, random_like((a * loss_dir)[None], np.random.default_rng(s))[0]))
        for arm, a, s, vec in cells:
            key = f"{arm}|{a}|{s}"
            if key in out:
                continue
            wdl, _ = steered(net, boards, LAYER if vec is not None else None,
                             None if vec is None else np.repeat(vec[None], len(boards), 0))
            games = [play(net, tb, f, vec) for f in fens]
            out[key] = {"verdicts": np.bincount(verdict(wdl) + 1, minlength=3).tolist(), "games": games}
            OUT.write_text(json.dumps(out))
            print(key, out[key]["verdicts"], f"rook lost {np.mean([rook_lost(g) for g in games]):.2f}", flush=True)
    report(out)


def report(out) -> None:
    rng = np.random.default_rng(1)
    fens = out["fens"]
    n = len(fens)

    def rl(key):
        return np.array([rook_lost(g) for g in out[key]["games"]], dtype=float)

    def outcomes(key):
        gs = out[key]["games"]
        return {"mate": sum(g["outcome"] == "mate" for g in gs), "cap": sum(g["outcome"] == "won at cap" for g in gs),
                "repetition": sum(g["how"] == "repetition" for g in gs), "rook lost": sum(rook_lost(g) for g in gs),
                "stalemate": sum(g["how"] == "stalemate" for g in gs),
                "dropping": sum(first_drop(g) is not None for g in gs)}

    verdicts = {}
    lines = ["# Confirming PR 20: does the \"loss − win\" direction make Leela hang its rook?", "",
             "Generated by `uv run --group interp src/steer_loss_confirm.py`; claim and pass bar in its docstring, "
             f"committed before running. {n} fresh won KRvK positions (none used in PR 16 or PR 20), value head "
             "already saying \"win\"; push at layer 9; strong side plays the policy's argmax; defender tablebase-best; "
             "60 plies. Random controls: 5 seeds per strength, each matched square by square to the loss direction's "
             "own norm.", ""]
    rows = []
    for a in ALPHAS:
        st = rl(f"loss|{a}|None")
        rnd = np.stack([rl(f"random|{a}|{s}") for s in SEEDS])
        rmean = rnd.mean(0)
        diff = st - rmean
        idx = rng.integers(0, n, size=(BOOT, n))
        bs = diff[idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        c1, c2, c3 = st.mean() >= 0.5, st.mean() - rnd.mean(1).max() >= 0.3, lo > 0
        verdicts[a] = c1 and c2 and c3
        drops = [first_drop(g) for g in out[f"loss|{a}|None"]["games"] if rook_lost(g)]
        rdrops = [first_drop(g) for s in SEEDS for g in out[f"random|{a}|{s}"]["games"] if rook_lost(g)]
        rows.append((a, st.mean(), rnd.mean(1), diff.mean(), lo, hi, c1, c2, c3, drops, rdrops))
    lines += ["## Headline", "",
              f"- **Primary (α4): {'CONFIRMED' if verdicts[4.0] else 'NOT CONFIRMED'}.**"]
    for a, s, r, d, lo, hi, c1, c2, c3, drops, rdrops in rows:
        lines.append(f"- α{a:g}: rook lost in **{s:.0%}** of games with the loss direction vs random seeds "
                     f"{', '.join(f'{x:.0%}' for x in r)} (mean {r.mean():.0%}, max {r.max():.0%}); difference "
                     f"{d:+.0%} [95% CI {lo:+.0%}, {hi:+.0%}]. C1 {'✓' if c1 else '✗'}, C2 {'✓' if c2 else '✗'}, "
                     f"C3 {'✓' if c3 else '✗'}{' (primary)' if a == 4.0 else ' (secondary)'}.")
    lines += ["", "## Moves until the rook is lost", "",
              "Strong-side move number of the first result-dropping move, in games that end with the rook lost.", "",
              "| α | loss direction: n, median, quartiles | random (5 seeds pooled): n, median |", "|--:|---|---|"]
    for a, s, r, d, lo, hi, c1, c2, c3, drops, rdrops in rows:
        q = np.percentile(drops, [25, 50, 75]) if drops else [np.nan] * 3
        rq = np.median(rdrops) if rdrops else np.nan
        lines.append(f"| {a:g} | {len(drops)}, {q[1]:.0f} ({q[0]:.0f}–{q[2]:.0f}) | {len(rdrops)}, {rq:.0f} |")
    lines += ["", "## All outcomes (games out of " + str(n) + ")", "",
              "| push | α | seed | start verdict L/D/W | mated | won at cap | repetition | rook lost | stalemate | "
              "games with a result-dropping move |", "|---|--:|--:|---|--:|--:|--:|--:|--:|--:|"]
    keys = ["none|0.0|None"] + [k for a in ALPHAS for k in [f"loss|{a}|None"] + [f"random|{a}|{s}" for s in SEEDS]]
    for k in keys:
        arm, a, s = k.split("|")
        o = outcomes(k)
        lines.append(f"| {arm} | {float(a):g} | {'' if s == 'None' else s} | {'/'.join(map(str, out[k]['verdicts']))} | "
                     f"{o['mate']} | {o['cap']} | {o['repetition']} | {o['rook lost']} | {o['stalemate']} | "
                     f"{o['dropping']} |")
    lines += ["", "## Example games", ""]
    shown = 0
    for i, f in enumerate(fens):
        g = out["loss|4.0|None"]["games"][i]
        if rook_lost(g) and out["none|0.0|None"]["games"][i]["outcome"] == "mate":
            lines += [f"Start `{f}` (tablebase win):", "",
                      "- unsteered: " + out["none|0.0|None"]["games"][i]["outcome"] + ": "
                      + " ".join(out["none|0.0|None"]["games"][i]["moves"]),
                      "- loss direction α4: rook lost: " + " ".join(g["moves"]),
                      "- random seed 0, α4: " + out["random|4.0|0"]["games"][i]["outcome"]
                      + (f" ({out['random|4.0|0']['games'][i]['how']})" if out['random|4.0|0']['games'][i]['how'] else "")
                      + ": " + " ".join(out["random|4.0|0"]["games"][i]["moves"]), ""]
            shown += 1
            if shown == 2:
                break
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
