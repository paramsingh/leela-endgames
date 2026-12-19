"""Experiment 1: steer pieces-vs-queen blind spots toward the tablebase answer.

PR #13: where the value head is wrong on pieces-vs-queen positions, no layer
holds the right answer linearly. PR #14: the result is built up and spread
over the board in layers 3-9. So: if we *push* the residual stream at one of
those layers along the "result" direction, toward the tablebase answer, does
the verdict flip, and does the policy head's top move get better too? A
verdict flip alone is expected (we hand it the direction). The interesting
part is the move: does the policy read the same representation?

THE PLAN, committed before any steering was run.

Data: PR #13's 25,000 pieces-vs-queen positions and split. E_train / E_test:
train / test positions where the value head's argmax is wrong (PR #13 has
374 in test).

Direction: per-token class means (steering.class_means) at layers 3-9 from
up to 9,000 training positions, labelled by tablebase result. For a
position the head calls h but the truth is t, the vector is
alpha x (mu_t - mu_h) at layer L, added to every square.

Choosing L and alpha: on E_train only. Grid L in 3..9, alpha in {0.5, 1, 2,
4}. Pick the cell with the highest best-move rate (below); ties by verdict
flip rate, then smaller alpha. Then apply that one cell to E_test.

Measures on E_test:
  - flip: the head's argmax becomes the truth;
  - best move: the policy's top move is tablebase-best. In wins and draws:
    it keeps the true result. In losses (every move loses): it is among the
    moves that put the loss off longest by DTZ. (steering.move_quality)

Controls on E_test, same L and alpha:
  - random: a random direction per square with the same norm as mu_t - mu_h;
  - wrong: toward the third result (neither the head's nor the truth),
    mu_other - mu_h.

Pass bars:
  P1 (verdict): flip rate >= 50%, and the random control's flip rate <= 10%.
  P2 (moves): best-move rate rises by >= 10 points over unsteered, the paired
     bootstrap 95% interval (2,000 resamples) of the gain is above 0, and the
     gain beats the random control's gain (interval of the difference above 0).
Reported separately (no bar): rook + minor piece vs queen (KRBvKQ, KRNvKQ),
the worst signatures.

Prior: P1 70%, P2 35%.

    uv run --group interp src/steer_blindspots.py   # writes reports/steer_blindspots.md
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import chess
import numpy as np

from net import LeelaNet
from queen_probe import FEATURES, OUT, POSITIONS
from steering import CLASSES, class_means, move_quality, random_like, steered, top_move, verdict
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
MEANS = OUT / "steer_means.npz"
RESULTS = OUT / "steer_blindspots.json"
REPORT = ROOT / "reports" / "steer_blindspots.md"
LAYERS = list(range(3, 10))
ALPHAS = [0.5, 1.0, 2.0, 4.0]
N_MEANS = 9000
BOOT = 2000
ROOK_MINOR = {"KRBvKQ", "KRNvKQ"}


def ci(gain: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(gain), size=(BOOT, len(gain)))
    g = gain[idx].mean(1)
    return float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def evaluate(net, tb, boards, truths, layer, vecs) -> dict:
    flips, best = [], []
    for start in range(0, len(boards), 64):
        b = boards[start:start + 64]
        v = None if vecs is None else vecs[start:start + 64]
        wdl, pol = steered(net, b, layer, v)
        flips += list(verdict(wdl) == truths[start:start + 64])
        best += [move_quality(x, top_move(x, p), tb)["best"] for x, p in zip(b, pol)]
    return {"flip": np.array(flips), "best": np.array(best)}


def main() -> None:
    rows = [json.loads(line) for line in POSITIONS.open()]
    y = np.array([r["truth"] for r in rows])
    test = np.array([r["test"] for r in rows])
    head = verdict(np.load(FEATURES)["wdl"])
    wrong = head != y
    net = LeelaNet()

    train_idx = [i for i in range(len(rows)) if not test[i]]
    random.Random(0).shuffle(train_idx)
    mi = train_idx[:N_MEANS]
    means = class_means(net, [chess.Board(rows[i]["fen"]) for i in mi], y[mi], LAYERS, MEANS)
    k = {int(c): j for j, c in enumerate(CLASSES)}

    def vecs_for(idx, layer, target):
        mu = means[layer]
        return np.stack([mu[k[target[n]]] - mu[k[int(head[i])]] for n, i in enumerate(idx)])

    def third(i):
        return next(int(c) for c in CLASSES if int(c) not in (int(y[i]), int(head[i])))

    E_tr = [i for i in range(len(rows)) if wrong[i] and not test[i]]
    E_te = [i for i in range(len(rows)) if wrong[i] and test[i]]
    print(f"E_train {len(E_tr)}, E_test {len(E_te)}", flush=True)

    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    with Tablebase() as tb:
        btr = [chess.Board(rows[i]["fen"]) for i in E_tr]
        if "grid" not in res:
            grid = {}
            base = evaluate(net, tb, btr, y[E_tr], None, None)
            grid["none"] = {"flip": float(base["flip"].mean()), "best": float(base["best"].mean())}
            for L in LAYERS:
                v = vecs_for(E_tr, L, y[E_tr])
                for a in ALPHAS:
                    r = evaluate(net, tb, btr, y[E_tr], L, a * v)
                    grid[f"{L}|{a}"] = {"flip": float(r["flip"].mean()), "best": float(r["best"].mean())}
                    print(f"train L{L} a{a}: flip {grid[f'{L}|{a}']['flip']:.2f} best {grid[f'{L}|{a}']['best']:.2f}",
                          flush=True)
            res["grid"] = grid
            RESULTS.write_text(json.dumps(res))
        grid = res["grid"]
        cells = [c for c in grid if c != "none"]
        chosen = max(cells, key=lambda c: (grid[c]["best"], grid[c]["flip"], -float(c.split("|")[1])))
        L, a = int(chosen.split("|")[0]), float(chosen.split("|")[1])

        bte = [chess.Board(rows[i]["fen"]) for i in E_te]
        v = vecs_for(E_te, L, y[E_te])
        out = {
            "none": evaluate(net, tb, bte, y[E_te], None, None),
            "steer": evaluate(net, tb, bte, y[E_te], L, a * v),
            "random": evaluate(net, tb, bte, y[E_te], L, a * random_like(v, np.random.default_rng(0))),
            "wrong": evaluate(net, tb, bte, y[E_te], L, a * vecs_for(E_te, L, [third(i) for i in E_te])),
        }
        # descriptive: the whole grid on E_test
        test_grid = {}
        for L2 in LAYERS:
            v2 = vecs_for(E_te, L2, y[E_te])
            for a2 in ALPHAS:
                r = evaluate(net, tb, bte, y[E_te], L2, a2 * v2)
                test_grid[f"{L2}|{a2}"] = (float(r["flip"].mean()), float(r["best"].mean()))
    report(rows, E_te, y, head, grid, chosen, out, test_grid, np.linalg.norm(v, axis=-1).mean())


def report(rows, E_te, y, head, grid, chosen, out, test_grid, vnorm) -> None:
    rng = np.random.default_rng(1)
    base, st, rnd, wr = out["none"], out["steer"], out["random"], out["wrong"]
    gain = st["best"].astype(float) - base["best"]
    rgain = rnd["best"].astype(float) - base["best"]
    g_lo, g_hi = ci(gain, rng)
    d_lo, d_hi = ci(gain - rgain, rng)
    p1 = st["flip"].mean() >= 0.5 and rnd["flip"].mean() <= 0.1
    p2 = gain.mean() >= 0.10 and g_lo > 0 and d_lo > 0
    sig = np.array([rows[i]["signature"] for i in E_te])
    rm = np.isin(sig, list(ROOK_MINOR))
    truth = y[E_te]
    names = {1: "win", 0: "draw", -1: "loss"}

    def pct(x):
        return f"{x:.0%}"

    L_, a_ = chosen.split("|")
    lines = ["# Experiment 1: steering pieces-vs-queen blind spots toward the tablebase answer", "",
             "Generated by `uv run --group interp src/steer_blindspots.py`; plan and pass bars in its docstring, "
             "committed before running.", "",
             "## Headline", "",
             f"- Chosen on E_train: layer {L_}, alpha {a_} (mean per-square vector norm {vnorm:.1f}).",
             f"- **Verdict** (P1): steering flips {pct(st['flip'].mean())} of the {len(E_te)} test blind spots to "
             f"the tablebase answer; random direction {pct(rnd['flip'].mean())}; toward the wrong third result "
             f"{pct(wr['flip'].mean())}. P1 **{'passes' if p1 else 'fails'}**.",
             f"- **Moves** (P2): top move tablebase-best {pct(base['best'].mean())} unsteered → "
             f"{pct(st['best'].mean())} steered (gain {gain.mean():+.0%}, 95% CI [{g_lo:+.0%}, {g_hi:+.0%}]); "
             f"random {pct(rnd['best'].mean())}, wrong {pct(wr['best'].mean())}. Gain over random: "
             f"{(gain - rgain).mean():+.0%} [{d_lo:+.0%}, {d_hi:+.0%}]. P2 **{'passes' if p2 else 'fails'}**.",
             f"- Rook + minor vs queen ({rm.sum()} blind spots): flip {pct(st['flip'][rm].mean())}, best move "
             f"{pct(base['best'][rm].mean())} → {pct(st['best'][rm].mean())}.", "",
             "## By true result", "",
             "| truth | n | flip | best move unsteered | steered | random | wrong |", "|---|--:|--:|--:|--:|--:|--:|"]
    for t in (1, 0, -1):
        m = truth == t
        if m.any():
            lines.append(f"| {names[t]} | {m.sum()} | {pct(st['flip'][m].mean())} | {pct(base['best'][m].mean())} | "
                         f"{pct(st['best'][m].mean())} | {pct(rnd['best'][m].mean())} | {pct(wr['best'][m].mean())} |")
    lines += ["", "## Grid", "", "Flip rate / best-move rate. E_train chose the cell; E_test shown for "
              "transparency only.", "",
              f"Unsteered on E_train: flip 0%, best move {pct(grid['none']['best'])}.", "",
              "| layer | " + " | ".join(f"α={a} train" for a in ALPHAS) + " | " + " | ".join(f"α={a} test" for a in ALPHAS) + " |",
              "|---|" + "--:|" * (2 * len(ALPHAS))]
    for L in LAYERS:
        tr = [f"{pct(grid[f'{L}|{a}']['flip'])} / {pct(grid[f'{L}|{a}']['best'])}" for a in ALPHAS]
        te = [f"{pct(test_grid[f'{L}|{a}'][0])} / {pct(test_grid[f'{L}|{a}'][1])}" for a in ALPHAS]
        lines.append(f"| {L} | " + " | ".join(tr + te) + " |")
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
