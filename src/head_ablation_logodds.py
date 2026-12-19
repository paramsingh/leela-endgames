"""Experiment 4b: the same ablations, measured where saturation can't hide them.

Experiment 4 measured effects as total variation of win/draw/loss
probabilities. On KPvK and KRvK the value head is ~100% sure and right, so
probabilities barely move whatever is ablated (KRvK random sets: 0.0000).
That makes the test insensitive, and the KRvK "pass" is a comparison of
numbers near zero.

THE PLAN, committed before this script was run.

Same held-out KPvK positions, same mean ablation, same top-5 heads for
pawn-king and pawn-promotion (from results/head_ablation/state.json), and
the first 30 of experiment 4's random head sets (layers 3-9, seed 0).
Effect = mean |change in log-odds of the true result|, log(p / (1 - p)),
p clipped to [1e-6, 1 - 1e-6]. KPvK only (KRvK's head is saturated at the
clip and would be noise in any metric).

Bar per relation: effect above the 95th percentile of the 30 random sets
AND at least 2x their mean. Reported with the share of positions whose true-
result log-odds fall by more than 1 (a factor ~2.7 in odds).

Prior: pawn-promotion 60%, pawn-king 25%.

    uv run --group interp src/head_ablation_logodds.py   # appends to reports/head_ablation.md
"""

from __future__ import annotations

import json

import chess
import numpy as np

from head_ablation import HEADS, N_DISC, N_RANDOM, REPORT, STATE, TOP, attention_and_means, run
from net import LeelaNet
from steering import CLASSES
from tablebase import Tablebase

N_SETS = 30


def logodds(w: np.ndarray, truth: np.ndarray) -> np.ndarray:
    order = [int(c) for c in CLASSES]  # wdl columns: win, draw, loss
    idx = np.array([order.index(t) for t in truth])
    p = np.clip(w[np.arange(len(w)), idx], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main() -> None:
    state = json.loads(STATE.read_text())
    net = LeelaNet()
    fens = state["fens"]["KPvK"]
    for _ in attention_and_means(net, fens[:N_DISC]):
        pass
    means = attention_and_means.means
    held = [chess.Board(f) for f in fens[N_DISC:]]
    with Tablebase() as tb:
        truth = np.array([int(tb.result(b)) for b in held])
    base = logodds(run(net, held, [], means), truth)
    rng = np.random.default_rng(0)
    sets = [[HEADS[i] for i in rng.choice(len(HEADS), TOP, replace=False)] for _ in range(N_RANDOM)][:N_SETS]

    def effect(heads):
        d = logodds(run(net, held, [tuple(h) for h in heads], means), truth) - base
        return float(np.abs(d).mean()), float((d < -1).mean())

    rand = [effect(s) for s in sets]
    print("random done", flush=True)
    rt = np.array([r[0] for r in rand])
    lines = ["", "## Follow-up (4b): log-odds instead of probabilities", "",
             "Pre-registered in `src/head_ablation_logodds.py` before it ran. KPvK held-out positions; effect = mean "
             "|change in log-odds of the true result|; 30 random sets of 5 heads from layers 3-9.", "",
             f"Random sets: mean {rt.mean():.3f}, 95th percentile {np.percentile(rt, 95):.3f}, max {rt.max():.3f}; "
             f"share of positions losing > 1 log-odds: mean {np.mean([r[1] for r in rand]):.1%}.", ""]
    for rel in ("pawn-king", "pawn-promotion"):
        heads = state["results"][rel]["heads"]
        e, big = effect(heads)
        ok = e > np.percentile(rt, 95) and e >= 2 * rt.mean()
        lines.append(f"- **{rel}** ({', '.join(f'L{L}H{h}' for L, h in heads)}): effect {e:.3f} "
                     f"({e / rt.mean():.1f}× random mean); positions losing > 1 log-odds {big:.1%}. "
                     f"**{'pass' if ok else 'fail'}**.")
        print(rel, e, big, flush=True)
    with REPORT.open("a") as f:
        f.write("\n".join(lines) + "\n")
    print("appended")


if __name__ == "__main__":
    main()
