"""Queen endings: is the right answer inside the network when the value head is wrong?

PR #8 found that the value errors that survive 1,000 nodes of search are
mostly pieces against a queen. Here we ask a narrower question about the raw
network (no search): in pieces-vs-queen positions where the value head gets
the tablebase result wrong, can a linear probe read the right result from the
residual stream at some layer? If a middle layer has it and the head doesn't,
the answer is computed and then lost. If no layer has it, the network never
works it out (at least not in a linearly readable form).

THE PLAN, committed before any position was generated or any probe trained.

Positions. The 10 pieces-vs-queen signatures from step 1 (White has two
pieces or pawns, no queen; Black has a lone queen): KBBvKQ, KBNvKQ, KBPvKQ,
KNNvKQ, KNPvKQ, KPPvKQ, KRBvKQ, KRNvKQ, KRPvKQ, KRRvKQ. In step 1 these had
130 value errors in 3,000 positions (4%), too few to test on, so we generate
2,500 fresh positions per signature the same way step 1 did (sampling.py:
random legal quiet positions, either side to move, rule-50 counter 0) with a
new seed, 25,000 in all. Positions whose result depends on the 50-move rule
(cursed wins, blessed losses) are dropped, as in step 1. Label: Syzygy
win / draw / loss for the side to move.

Value head. The PyTorch copy of the network (net.py, checked against lc0).
"Wrong" = the argmax of its win/draw/loss differs from the tablebase, as in
step 1.

Split. Train 60%, test 40%, by group. A group is a placement of the pieces up
to board symmetry (the 8 symmetries for pawnless positions, left-right mirror
with pawns), ignoring the side to move. So a position and its mirror image,
or the same placement with the other side to move, never sit on both sides
of the split.

Where we probe (17 points). The embedding output (before layer 0), the
output of each of the 15 encoder layers (after its second layer norm, i.e.
the residual stream the next layer reads), and two points inside the value
head: its per-square embedding (64 x 32, flattened: exactly what the head's
dense layers read) and its 128-unit hidden layer. For the 768-wide residual
points we pool over the 64 squares: mean and max, concatenated (1,536
features). Pooling loses information, so a sanity bar below checks it isn't
losing too much.

Probe. Multinomial logistic regression (win / draw / loss) on standardized
features, L2, C picked by 3-fold cross-validation on the training positions
from {0.003, 0.03, 0.3}. Trained on all training positions, not only errors.

Key measure. Accuracy on the test positions where the value head is wrong
(call that set E). The head scores 0% on E by definition.

Controls, each scored on E:
  - input probe: the same probe on the raw input planes for the current
    position (12 piece planes x 64 squares + side to move);
  - signature baseline: predict the most common training result for the
    position's signature and side to move;
  - shuffled-label probe: per point, the probe retrained (same C) with the
    training labels permuted (seed 0).

Pass bars, fixed now:
  - Sanity: the layer-14 probe's overall test accuracy is within 5 points of
    the value head's. If not, pooling loses too much and the residual-point
    results are not trusted; the value-head-embedding probe (no pooling)
    still is.
  - A point "has the answer" if its accuracy on E is >= 50%, at least 15
    points above the best of the three controls on E, and the paired
    bootstrap 95% interval (2,000 resamples of E) of that gap is above 0.
  - Headline outcome:
      A. computed, then lost: some point has the answer, and the last
         encoder layer's accuracy on E is at least 15 points below the best
         point's;
      B. computed but not read out: the last layer has the answer too (the
         residual stream has it; the head misreads it);
      C. never computed (linearly): no point has the answer.

Hypotheses. H1 (A or B): a middle layer reads the right result on at least
half of the head's errors. H0 (C): it doesn't. My prior is C at about 60%:
step 1 errors are spread thinly over many positions, and PR #8 showed a
little search fixes most of them, which suggests the raw network simply
lacks the lookahead, not that it computes and discards the answer.

Also reported, not used for the verdict: accuracy on the test positions the
head gets right; per-signature counts; whether E positions are mostly one
kind of mistake (e.g. draws called wins).

    uv run --group interp src/queen_probe.py   # writes reports/queen_probe.md
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import chess
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from net import LeelaNet, encode
from sampling import sample_cohort
from tablebase import Result, Tablebase

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "queen_probe"
POSITIONS = OUT / "positions.jsonl"
FEATURES = OUT / "features.npz"
PROBES = OUT / "probes.json"
REPORT = ROOT / "reports" / "queen_probe.md"

SIGNATURES = ["KBBvKQ", "KBNvKQ", "KBPvKQ", "KNNvKQ", "KNPvKQ", "KPPvKQ",
              "KRBvKQ", "KRNvKQ", "KRPvKQ", "KRRvKQ"]
PER_SIGNATURE = 2500
SEED = 7
TEST_SHARE = 0.4
CS = [0.003, 0.03, 0.3]
CV_FOLDS = 3
BOOT = 2000
HAS_ANSWER, MARGIN, LOST, SANITY = 0.5, 0.15, 0.15, 0.05

POINTS = (["ip_add_gate"] + [f"encoder{layer}/ln2" for layer in range(15)]
          + ["value/embed/mish", "value/dense1/mish"])
LABELS = ["embedding"] + [f"layer {layer}" for layer in range(15)] + ["value-head embedding", "value-head hidden"]
CLASSES = [Result.WIN, Result.DRAW, Result.LOSS]
NAMES = {Result.WIN: "win", Result.DRAW: "draw", Result.LOSS: "loss"}


# --- data --------------------------------------------------------------------------

def group_key(b: chess.Board) -> str:
    """The placement up to board symmetry, ignoring the side to move."""
    pawns = bool(b.pieces(chess.PAWN, chess.WHITE) | b.pieces(chess.PAWN, chess.BLACK))
    variants = [b.copy(), b.transform(chess.flip_horizontal)]
    if not pawns:
        extra = [chess.flip_vertical, chess.flip_diagonal, chess.flip_anti_diagonal]
        for v in list(variants):
            variants += [v.transform(t) for t in extra]
        variants += [v.transform(chess.flip_vertical).transform(chess.flip_horizontal) for v in list(variants)]
    return min(v.board_fen() for v in variants)


def is_test(key: str) -> bool:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < TEST_SHARE


def generate(net: LeelaNet) -> list[dict]:
    if POSITIONS.exists():
        return [json.loads(line) for line in POSITIONS.open()]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with Tablebase() as tb:
        for sig in SIGNATURES:
            kept = 0
            for b in sample_cohort(sig, PER_SIGNATURE * 2, seed=SEED):
                if kept == PER_SIGNATURE:
                    break
                wdl = tb.wdl(b)
                if wdl in (1, -1):  # cursed win / blessed loss
                    continue
                key = group_key(b)
                rows.append({"signature": sig, "fen": b.fen(), "truth": int(tb.result(b)),
                             "group": key, "test": is_test(key)})
                kept += 1
            print(f"{sig}: {kept}", flush=True)
    with POSITIONS.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def capture(net: LeelaNet, boards: list[chess.Board]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Pooled features at every point, and the head's win/draw/loss."""
    import torch
    n = len(boards)
    with torch.no_grad(), net._capture(POINTS) as store:
        out = net.model(net.inputs(boards))
    from net import _named_output
    wdl = _named_output(out, "wdl").float().cpu().numpy()
    feats = {}
    for p in POINTS:
        x = store[p].float().cpu().numpy()
        if p == "value/dense1/mish":
            feats[p] = x.reshape(n, -1)
        elif p == "value/embed/mish":
            feats[p] = x.reshape(n, 64 * 32)
        else:
            x = x.reshape(n, 64, 768)
            feats[p] = np.concatenate([x.mean(1), x.max(1)], axis=1)
    return feats, wdl


def input_features(b: chess.Board) -> np.ndarray:
    planes = encode(b)
    return np.concatenate([planes[:12].ravel(), [float(b.turn == chess.WHITE)]])


def featurize(rows: list[dict], net: LeelaNet) -> dict[str, np.ndarray]:
    if FEATURES.exists():
        return dict(np.load(FEATURES))
    boards = [chess.Board(r["fen"]) for r in rows]
    store = {p: [] for p in POINTS}
    wdl = []
    for start in range(0, len(boards), 64):
        f, w = capture(net, boards[start:start + 64])
        for p in POINTS:
            store[p].append(f[p].astype(np.float16))
        wdl.append(w)
        print(f"features {start + len(f[POINTS[0]])}/{len(boards)}", end="\r", flush=True)
    data = {p: np.concatenate(v) for p, v in store.items()}
    data["wdl"] = np.concatenate(wdl)
    data["input"] = np.stack([input_features(b) for b in boards]).astype(np.float16)
    np.savez(FEATURES, **{k.replace("/", "|"): v for k, v in data.items()})
    return {k.replace("/", "|"): v for k, v in data.items()}


# --- probes ------------------------------------------------------------------------

def probe(Xtr, ytr) -> GridSearchCV:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    grid = GridSearchCV(pipe, {"logisticregression__C": CS}, cv=CV_FOLDS, n_jobs=3)
    return grid.fit(Xtr.astype(np.float32), ytr)


def boot_gap(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of mean(a) - mean(b) over paired resamples."""
    n = len(a)
    idx = rng.integers(0, n, size=(BOOT, n))
    gaps = a[idx].mean(1) - b[idx].mean(1)
    return float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))


def main() -> None:
    net = LeelaNet()
    rows = generate(net)
    data = featurize(rows, net)
    y = np.array([r["truth"] for r in rows])
    test = np.array([r["test"] for r in rows])
    head = np.array([CLASSES[i] for i in data["wdl"].argmax(1)])
    head_ok = head == y
    E = test & ~head_ok
    print(f"\n{len(rows)} positions, {test.sum()} test, {E.sum()} test errors", flush=True)

    # Signature baseline
    sig = np.array([f"{r['signature']}-{chess.Board(r['fen']).turn}" for r in rows])
    majority = {s: Counter(y[~test & (sig == s)]).most_common(1)[0][0] for s in set(sig[~test])}
    sig_pred = np.array([majority.get(s, Result.LOSS) for s in sig])

    results = {}
    if PROBES.exists():
        results = json.loads(PROBES.read_text())
    rng = np.random.default_rng(0)
    perm = rng.permutation((~test).sum())
    for key, label in [("input", "raw input")] + list(zip(POINTS, LABELS)):
        k = key.replace("/", "|")
        if label in results:
            continue
        X = data[k]
        model = probe(X[~test], y[~test])
        pred = model.predict(X.astype(np.float32))
        best_c = model.best_params_["logisticregression__C"]
        shuf_model = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=3000))
        shuf = shuf_model.fit(X[~test].astype(np.float32), y[~test][perm]).predict(X[E].astype(np.float32))
        results[label] = {"C": model.best_params_["logisticregression__C"],
                          "pred_test": pred[test].tolist(), "shuffled_E": shuf.tolist()}
        PROBES.write_text(json.dumps(results))
        acc_e = float((pred[E] == y[E]).mean())
        print(f"{label}: test acc {(pred[test] == y[test]).mean():.3f}  on head errors {acc_e:.3f}", flush=True)
    report(rows, y, test, head, E, sig_pred, results)


def report(rows, y, test, head, E, sig_pred, results) -> None:
    rng = np.random.default_rng(1)
    yt, Et = y[test], E[test]
    yE = y[E]
    acc = {label: np.array(r["pred_test"]) == yt for label, r in results.items()}
    head_acc = float((head[test] == yt).mean())
    sig_E = sig_pred[E] == yE
    input_E = acc["raw input"][Et]
    rows_out = []
    verdicts = {}
    for label in LABELS:
        a_E = acc[label][Et]
        shuf_E = np.array(results[label]["shuffled_E"]) == yE
        controls = {"input": input_E, "signature": sig_E, "shuffled": shuf_E}
        best_name = max(controls, key=lambda c: controls[c].mean())
        lo, hi = boot_gap(a_E.astype(float), controls[best_name].astype(float), rng)
        has = a_E.mean() >= HAS_ANSWER and a_E.mean() - controls[best_name].mean() >= MARGIN and lo > 0
        verdicts[label] = has
        rows_out.append((label, acc[label].mean(), acc[label][~Et].mean(), a_E.mean(), shuf_E.mean(),
                         best_name, a_E.mean() - controls[best_name].mean(), lo, hi, has))

    sanity = acc["layer 14"].mean() >= head_acc - SANITY
    best = max(LABELS, key=lambda lab: acc[lab][Et].mean())
    last = acc["layer 14"][Et].mean()
    any_has = any(verdicts[lab] for lab in LABELS)
    if not any_has:
        outcome = "C. never computed (linearly)"
    elif verdicts["layer 14"]:
        outcome = "B. computed but not read out"
    elif acc[best][Et].mean() - last >= LOST:
        outcome = "A. computed, then lost"
    else:
        outcome = "unclassified: some point has the answer but the last layer is within 15 points of it"

    kinds = Counter((NAMES[Result(int(t))], NAMES[Result(int(h))]) for t, h in zip(yE, head[E]))
    sigs = Counter(r["signature"] for r, e in zip(rows, E) if e)
    n_sig = Counter(r["signature"] for r, t in zip(rows, test) if t)

    def pct(x: float) -> str:
        return f"{x:.0%}"

    L = ["# Queen endings: is the right result inside the network when the value head is wrong?", "",
         "Generated by `uv run --group interp src/queen_probe.py`. The plan, controls and pass bars are in "
         "that file's docstring, committed before any position was generated.", "",
         "## Headline", "",
         f"- Outcome: **{outcome}**.",
         f"- {len(rows):,} positions, {test.sum():,} on the test side; the value head gets "
         f"{pct(head_acc)} of test positions right and is wrong on **{E.sum()}** (the set E).",
         f"- Best point on E: {best}, {pct(acc[best][Et].mean())}. Layer 14: {pct(last)}. "
         f"Controls on E: raw input {pct(input_E.mean())}, signature baseline {pct(sig_E.mean())}.",
         f"- Sanity (layer-14 probe within {SANITY:.0%} of the head overall): "
         f"{'passed' if sanity else 'FAILED'} ({pct(acc['layer 14'].mean())} vs {pct(head_acc)}).", "",
         "## Every point", "",
         "Accuracy of a linear probe for the tablebase result (win / draw / loss, side to move). *All*: every "
         "test position. *Head right*: test positions the value head gets right. *Head wrong (E)*: the ones "
         "it gets wrong. *Gap*: accuracy on E minus the best control on E, with a paired bootstrap 95% "
         "interval.", "",
         "| point | all | head right | head wrong (E) | shuffled on E | best control | gap | 95% interval | has the answer |",
         "|---|--:|--:|--:|--:|---|--:|---|---|",
         f"| raw input | {pct(acc['raw input'].mean())} | {pct(acc['raw input'][~Et].mean())} | {pct(input_E.mean())} | | | | | |",
         f"| signature baseline | {pct((sig_pred[test] == yt).mean())} | {pct((sig_pred[test] == yt)[~Et].mean())} | {pct(sig_E.mean())} | | | | | |",
         f"| value head | {pct(head_acc)} | 100% | 0% | | | | | |"]
    for label, a, a_ok, a_E, sh, bn, gap, lo, hi, has in rows_out:
        L.append(f"| {label} | {pct(a)} | {pct(a_ok)} | **{pct(a_E)}** | {pct(sh)} | {bn} | {gap:+.0%} | "
                 f"[{lo:+.0%}, {hi:+.0%}] | {'**yes**' if has else 'no'} |")
    L += ["", "## What the head gets wrong", "",
          "| truth | head says | count |", "|---|---|--:|"]
    L += [f"| {t} | {h} | {n} |" for (t, h), n in kinds.most_common()]
    L += ["", "| signature | test positions | head wrong | rate |", "|---|--:|--:|--:|"]
    L += [f"| {s} | {n_sig[s]} | {sigs[s]} | {sigs[s] / n_sig[s]:.1%} |" for s in SIGNATURES]
    REPORT.write_text("\n".join(L) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
