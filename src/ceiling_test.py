"""Step 2, part 7: a ceiling for describing each neuron from the board.

PR #10 and PR #11 asked whether a hand-written description predicts when a
neuron fires strongly. Most failed on precision. That leaves two readings:
the words were missing (a better describer would succeed), or the neuron is
mixed (nothing short and nameable picks out its firing). This test puts a
ceiling on the first reading: train classifiers on input-level features and
see how well *they* can do. If even a flexible classifier stays under 50%
precision, the neuron is mixed relative to anything nameable at the input
level. If a classifier clears it, a description exists, though it may be
long.

THE PLAN, fixed in this file and committed before any result was looked at:

Neurons: the 46 PR #10 described (every random neuron with at least 20
strong discovery positions). We report three groups: the 5 from PR #11, the 4
that passed PR #10 (sanity check: a ceiling should clear those easily), and
all 46.

Labels: "strong" exactly as in PR #10, peak >= max(0.5, 0.5 x 99.9th
percentile of discovery peaks), thresholds from the first 3,000 positions.

Data: train on pool positions [0, 6000) (PR #10's discovery + held-out; all
hand descriptions were written from these). Test on [6000, 9000), the
positions PR #11 tested on, so the 5 neurons compare like for like. No model
choice below looks at the test positions.

Features (all from the side to move's view, ranks mirrored when Black is to
move, as the network sees the board):
  - pieces: 12 x 64 one-hot (our/their x 6 piece types x square), plus a
    White-to-move flag (the mirror hides it);
  - relations: piece counts per type and side, material ours / theirs /
    difference, king distance, each king's edge distance and rank, in check,
    our legal moves, squares attacked by each side (64 + 64 maps and two
    counts), and the tablebase result (win / draw / loss, one-hot). Result
    is included because PR #10's descriptions may use it.

Classifiers, three levels of "nameable":
  - tree: a decision tree, depth 4, min 20 positions a leaf. At most 16
    leaves: a description of a few clauses. The closest to what a person
    writes.
  - logistic: L2 logistic regression on standardized features, C = 0.1.
    A weighted sum of board facts.
  - boosted: gradient-boosted trees (HistGradientBoosting, 200 rounds, depth
    4 leaves <= 15, learning rate 0.1). Generous: hundreds of trees. If this
    fails, it is hard to argue a description was merely missing.
  All use class_weight="balanced". Fixed settings, no tuning.

Decision threshold: chosen on the training set only, from 5-fold
out-of-fold scores: the highest score threshold whose out-of-fold recall is
at least 80%. Then applied unchanged to the test set.

Scored on the test set, per neuron and classifier:
  - recall and precision at that threshold (the PR #10 bar: recall >= 80%,
    precision >= 50%);
  - average precision (threshold-free area under precision-recall);
  - the PR #10 and PR #11 hand descriptions' recall and precision on the
    same positions, for comparison.

Verdict per neuron: "nameable at the input level" if the boosted classifier
reaches precision >= 50% with recall >= 70% on test (recall can slip a bit
from the 80% target when the threshold moves to new positions); "mixed even
for a classifier" otherwise. "Short rule exists" if the depth-4 tree alone
passes the same bar.

Not here: a small MLP (boosted trees already give a generous ceiling on
tabular features), and features from inside the network (a probe on
the layer's input would just re-read the network, not name a board fact).

    uv run --group interp src/ceiling_test.py   # writes reports/ceiling_test.md
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from describe_neurons import DISCOVERY, position_pool, run, strong_threshold
from net import LeelaNet
from neuron_audit import pick_neurons
from neuron_descriptions import DESCRIPTIONS, PRECISION, RECALL
from neuron_descriptions_geometry import GEOMETRY
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
HELDOUT = ROOT / "results" / "describe_heldout.npz"
TEST = ROOT / "results" / "ceiling_test_peaks.npz"
FEATURES = ROOT / "results" / "ceiling_features.npz"
REPORT = ROOT / "reports" / "ceiling_test.md"

TRAIN = (0, 6000)
TEST_RANGE = (6000, 9000)
TARGET_RECALL = 0.8
VERDICT_RECALL = 0.7
FOLDS = 5

PR11 = [(3, 824), (0, 403), (7, 538), (14, 492), (14, 1021)]
PR10_PASS = [(2, 934), (3, 5), (4, 127), (6, 686)]

PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def seen(sq: int, b: chess.Board) -> int:
    """Square as the side to move sees it (ranks mirrored for Black)."""
    return sq if b.turn == chess.WHITE else chess.square_mirror(sq)


def edge(sq: int) -> int:
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return min(f, 7 - f, r, 7 - r)


def features(b: chess.Board, result: int) -> np.ndarray:
    me, op = b.turn, not b.turn
    planes = np.zeros((2, 6, 64), dtype=np.float32)
    for sq, p in b.piece_map().items():
        planes[0 if p.color == me else 1, PIECES.index(p.piece_type), seen(sq, b)] = 1
    att = np.zeros((2, 64), dtype=np.float32)
    for k, color in enumerate((me, op)):
        for sq in chess.SQUARES:
            if b.is_attacked_by(color, sq):
                att[k, seen(sq, b)] = 1
    value = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    counts = [len(b.pieces(p, c)) for c in (me, op) for p in PIECES[:5]]
    mat = [sum(value[p] * len(b.pieces(p, c)) for p in value) for c in (me, op)]
    ok, tk = b.king(me), b.king(op)
    rel = counts + mat + [mat[0] - mat[1], chess.square_distance(ok, tk), edge(ok), edge(tk),
                          chess.square_rank(seen(ok, b)), chess.square_rank(seen(tk, b)),
                          int(b.is_check()), b.legal_moves.count(), att[0].sum(), att[1].sum(),
                          int(result == 1), int(result == 0), int(result == -1), int(b.turn == chess.WHITE)]
    return np.concatenate([planes.ravel(), att.ravel(), np.array(rel, dtype=np.float32)])


def models() -> dict[str, object]:
    return {
        "tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight="balanced",
                                       random_state=0),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced",
                                                                        max_iter=2000)),
        "boosted": HistGradientBoostingClassifier(max_iter=200, max_depth=4, max_leaf_nodes=15,
                                                  learning_rate=0.1, class_weight="balanced",
                                                  random_state=0),
    }


def pick_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    """Highest threshold whose recall on y is at least TARGET_RECALL."""
    pos = np.sort(scores[y])[::-1]
    k = int(np.ceil(TARGET_RECALL * len(pos))) - 1
    return float(pos[max(k, 0)])


def rp(pred: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    recall = float(pred[y].mean()) if y.any() else float("nan")
    precision = float(y[pred].mean()) if pred.any() else float("nan")
    return recall, precision


def load(neurons, fens, net):
    d, h = np.load(DISCOVERY), np.load(HELDOUT)
    train_peak = np.concatenate([d["peak"], h["peak"]])
    if TEST.exists():
        test_peak = np.load(TEST)["peak"]
    else:
        test_peak, _ = run(fens[TEST_RANGE[0]:TEST_RANGE[1]], neurons, net, label="test")
        np.savez_compressed(TEST, peak=test_peak)
    return d["peak"], train_peak, test_peak


def main() -> None:
    neurons = pick_neurons()
    pool = position_pool()
    fens = pool[:TEST_RANGE[1]]
    boards = [chess.Board(f) for f in fens]
    disc_peak, train_peak, test_peak = load(neurons, fens, LeelaNet() if not TEST.exists() else None)

    with Tablebase() as tb:
        results = np.array([int(tb.result(b)) for b in boards])
        if FEATURES.exists():
            X = np.load(FEATURES)["X"]
        else:
            X = np.stack([features(b, r) for b, r in zip(boards, results)])
            np.savez_compressed(FEATURES, X=X)
        Xtr, Xte = X[TRAIN[0]:TRAIN[1]], X[TEST_RANGE[0]:TEST_RANGE[1]]
        test_boards = boards[TEST_RANGE[0]:TEST_RANGE[1]]

        rows = []
        for j, (layer, neuron) in enumerate(neurons):
            desc = DESCRIPTIONS.get((layer, neuron))
            if desc is None:
                continue
            t = strong_threshold(disc_peak[:, j])
            ytr, yte = train_peak[:, j] >= t, test_peak[:, j] >= t
            row = {"name": f"L{layer}N{neuron}", "key": (layer, neuron), "n_train": int(ytr.sum()),
                   "n_test": int(yte.sum())}
            holds = np.array([desc.holds(b, tb) for b in test_boards])
            row["pr10"] = rp(holds, yte)
            if (layer, neuron) in GEOMETRY:
                g = np.array([GEOMETRY[(layer, neuron)].holds(b, tb) for b in test_boards])
                row["pr11"] = rp(g, yte)
            cv = StratifiedKFold(FOLDS, shuffle=True, random_state=0)
            for name, model in models().items():
                oof = cross_val_predict(model, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
                thr = pick_threshold(oof, ytr)
                model.fit(Xtr, ytr)
                s = model.predict_proba(Xte)[:, 1]
                rec, prec = rp(s >= thr, yte)
                row[name] = (rec, prec, float(average_precision_score(yte, s)) if yte.any() else float("nan"))
            rows.append(row)
            print(f"{row['name']}: " + "  ".join(f"{m} R{row[m][0]:.2f} P{row[m][1]:.2f}" for m in models()),
                  flush=True)
    write_report(rows)


def ok(r: tuple, recall: float = VERDICT_RECALL) -> bool:
    return r[0] >= recall and r[1] >= PRECISION


def pct(x: float) -> str:
    return "" if x != x else f"{x:.0%}"


def write_report(rows: list[dict]) -> None:
    by = {r["key"]: r for r in rows}
    nameable = [r for r in rows if ok(r["boosted"])]
    short = [r for r in rows if ok(r["tree"])]
    desc_pass = [r for r in rows if r["pr10"][0] >= RECALL and r["pr10"][1] >= PRECISION]

    def table(keys) -> list[str]:
        out = ["| neuron | strong (test) | PR #10 desc R / P | PR #11 desc R / P | tree R / P | logistic R / P | "
               "boosted R / P | boosted AP | verdict |", "|---|--:|--:|--:|--:|--:|--:|--:|---|"]
        for k in keys:
            r = by[k]
            p11 = f"{pct(r['pr11'][0])} / {pct(r['pr11'][1])}" if "pr11" in r else ""
            verdict = ("short rule" if ok(r["tree"]) else "nameable" if ok(r["boosted"]) else "**mixed**")
            out.append(f"| {r['name']} | {r['n_test']} | {pct(r['pr10'][0])} / {pct(r['pr10'][1])} | {p11} | "
                       + " | ".join(f"{pct(r[m][0])} / {pct(r[m][1])}" for m in ("tree", "logistic", "boosted"))
                       + f" | {pct(r['boosted'][2])} | {verdict} |")
        return out

    L = ["# Ceiling test: can a classifier on board features predict strong firing?", "",
         "Generated by `uv run --group interp src/ceiling_test.py`; the plan and every threshold are in that "
         "file's docstring, committed before the results. Train on pool positions [0, 6000), test on "
         "[6000, 9000). R / P = recall / precision on the test positions, at a threshold picked on the "
         f"training positions for {TARGET_RECALL:.0%} recall. AP = average precision (threshold-free). "
         f"Verdict: *short rule* if the depth-4 tree reaches recall ≥ {VERDICT_RECALL:.0%} and precision ≥ "
         f"{PRECISION:.0%}; *nameable* if only the boosted trees do; *mixed* if neither.", "",
         "## Headline", "",
         f"- Boosted trees clear the bar for **{len(nameable)} of {len(rows)}** neurons; a depth-4 tree "
         f"(≤16 clauses) for **{len(short)} of {len(rows)}**. PR #10's hand descriptions pass for "
         f"{len(desc_pass)} of {len(rows)} on these same positions.",
         f"- PR #11's five: {sum(ok(by[k]['boosted']) for k in PR11)} of 5 nameable by boosted trees, "
         f"{sum(ok(by[k]['tree']) for k in PR11)} of 5 by a depth-4 tree.",
         f"- Sanity check, PR #10's four passes: {sum(ok(by[k]['boosted']) for k in PR10_PASS)} of 4 by boosted "
         f"trees, {sum(ok(by[k]['tree']) for k in PR10_PASS)} of 4 by a depth-4 tree.", "",
         "## PR #11's five", ""] + table(PR11) + ["", "## PR #10's four passes (sanity check)", ""] + \
        table(PR10_PASS) + ["", "## All 46", ""] + table(sorted(by, key=lambda k: -by[k]["boosted"][1]))
    REPORT.write_text("\n".join(L) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
