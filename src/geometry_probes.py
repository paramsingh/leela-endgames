"""Experiment 3: when do pawn-ending geometry facts become linearly readable?

PR #14 found two stages in pieces-vs-queen endings: layers 0-2 rework each
square where it stands; layers 3-9 spread information across the board. If
that is how the network works in general, facts that relate two distant
pieces should only become readable once the spreading starts (layer 3+),
while facts about one piece should be readable from the start.

THE PLAN, committed before any position was generated or probe trained.

Positions: fresh quiet positions from sampling.py (seed 13), 8,000 KPvK and
8,000 KPvKP, either side to move, White's pawn is the "pawn" below. Split
60/40 by symmetry group (queen_probe.group_key), as in PR #13.

Labels (computed from the board, not the network):
  relational (two pieces):
  - square rule (KPvK): Black's king is inside the "square" of White's pawn.
    n = moves the pawn needs to promote (a pawn on its 2nd rank can step two),
    d = king distance from Black's king to the promotion square; inside if
    d <= n when Black is to move, d <= n - 1 when White is to move;
  - king distance (both sets): Chebyshev distance between the kings, 1..7
    (multiclass);
  - opposition (both sets): the kings stand on one file or rank with exactly
    one square between them;
  - passed pawn (KPvKP): no Black pawn on White's pawn's file or the
    neighbouring files in front of it.
  local (one piece), the sanity check:
  - pawn rank (both sets): White's pawn's rank, 2..7 (multiclass).

Probes: as PR #13. Pooled residual stream (mean and max over squares) at
the embedding and each layer's output; multinomial logistic regression,
class_weight "balanced", C by 3-fold CV on train from {0.003, 0.03, 0.3}.
Score: balanced accuracy on the test side. Controls: the raw input planes,
and labels shuffled (seed 0) at every point.

Readable layer of a fact: the first point reaching embedding + 90% of the
way to its best point.

Pass bars, per relational fact:
  "stage 2" if its readable layer is in 3..9 AND the embedding's balanced
  accuracy is at least 10 points below the best point's.
  The local fact (pawn rank) is the sanity check: it should be readable at
  the embedding (within 2 points of its best).
  Overall: H1 holds if at least 3 of the 4 relational facts are stage 2.

Prior: 50%. Max-pooling over squares can't express most relations
linearly at the embedding, so a late readable layer is plausible; but layer
0 already has attention, so it could be earlier.

    uv run --group interp src/geometry_probes.py   # writes reports/geometry_probes.md
"""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from net import LeelaNet, encode
from queen_probe import group_key, is_test
from sampling import sample_cohort

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "geometry_probes"
DATA = OUT / "data.npz"
RESULTS = OUT / "results.json"
REPORT = ROOT / "reports" / "geometry_probes.md"
POINTS = ["ip_add_gate"] + [f"encoder{layer}/ln2" for layer in range(15)]
LABELS = ["embedding"] + [f"layer {layer}" for layer in range(15)]
N = 8000
CS = [0.003, 0.03, 0.3]
FACTS = {  # name: (sets it applies to, relational?)
    "square rule": ({"KPvK"}, True),
    "king distance": ({"KPvK", "KPvKP"}, True),
    "opposition": ({"KPvK", "KPvKP"}, True),
    "passed pawn": ({"KPvKP"}, True),
    "pawn rank": ({"KPvK", "KPvKP"}, False),
}


def labels(b: chess.Board) -> dict[str, int]:
    wp = next(iter(b.pieces(chess.PAWN, chess.WHITE)))
    f, r = chess.square_file(wp), chess.square_rank(wp)
    n = 7 - r - (1 if r == 1 else 0)
    d = chess.square_distance(b.king(chess.BLACK), chess.square(f, 7))
    inside = d <= (n if b.turn == chess.BLACK else n - 1)
    wk, bk = b.king(chess.WHITE), b.king(chess.BLACK)
    aligned = chess.square_file(wk) == chess.square_file(bk) or chess.square_rank(wk) == chess.square_rank(bk)
    opp = aligned and chess.square_distance(wk, bk) == 2
    passed = not any(chess.square_file(bp) in (f - 1, f, f + 1) and chess.square_rank(bp) > r
                     for bp in b.pieces(chess.PAWN, chess.BLACK))
    return {"square rule": int(inside), "king distance": chess.square_distance(wk, bk), "opposition": int(opp),
            "passed pawn": int(passed), "pawn rank": r + 1}


@torch.no_grad()
def build(net: LeelaNet) -> dict:
    if DATA.exists():
        d = np.load(DATA, allow_pickle=True)
        return {k: d[k] for k in d.files}
    OUT.mkdir(parents=True, exist_ok=True)
    boards, sets = [], []
    for sig in ("KPvK", "KPvKP"):
        bs = sample_cohort(sig, N, seed=13)
        boards += bs
        sets += [sig] * len(bs)
    feats = {p: [] for p in POINTS}
    for start in range(0, len(boards), 64):
        chunk = boards[start:start + 64]
        with net._capture(POINTS) as store:
            net.model(net.inputs(chunk))
        for p in POINTS:
            x = store[p].reshape(len(chunk), 64, 768).float().numpy()
            feats[p].append(np.concatenate([x.mean(1), x.max(1)], 1).astype(np.float16))
        print(f"features {start + len(chunk)}/{len(boards)}", end="\r", flush=True)
    data = {p.replace("/", "|"): np.concatenate(v) for p, v in feats.items()}
    data["input"] = np.stack([np.concatenate([encode(b)[:12].ravel(), [float(b.turn)]]) for b in boards]).astype(np.float16)
    lab = [labels(b) for b in boards]
    for fact in FACTS:
        data["y_" + fact] = np.array([x[fact] for x in lab])
    data["set"] = np.array(sets)
    data["test"] = np.array([is_test(group_key(b)) for b in boards])
    np.savez(DATA, **data)
    return data


def probe(Xtr, ytr):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    return GridSearchCV(pipe, {"logisticregression__C": CS}, cv=3, n_jobs=3).fit(Xtr, ytr)


def main() -> None:
    net = LeelaNet()
    data = build(net)
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    test = data["test"]
    rng = np.random.default_rng(0)
    for fact, (sets, _) in FACTS.items():
        m = np.isin(data["set"], list(sets))
        y = data["y_" + fact]
        tr, te = m & ~test, m & test
        perm = rng.permutation(tr.sum())
        for key, label in [("input", "raw input")] + list(zip(POINTS, LABELS)):
            name = f"{fact}|{label}"
            if name in res:
                continue
            X = data[key.replace("/", "|")].astype(np.float32)
            model = probe(X[tr], y[tr])
            ba = balanced_accuracy_score(y[te], model.predict(X[te]))
            c = model.best_params_["logisticregression__C"]
            shuf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
            sba = balanced_accuracy_score(y[te], shuf.fit(X[tr], y[tr][perm]).predict(X[te]))
            res[name] = {"ba": float(ba), "shuffled": float(sba), "n_test": int(te.sum())}
            RESULTS.write_text(json.dumps(res))
            print(f"{name}: {ba:.3f} (shuffled {sba:.3f})", flush=True)
    report(res, data)


def report(res, data) -> None:
    lines = ["# Experiment 3: when do pawn-ending geometry facts become readable?", "",
             "Generated by `uv run --group interp src/geometry_probes.py`; plan and pass bars in its docstring, "
             "committed before running. Balanced accuracy of a linear probe on held-out positions.", ""]
    verdicts = {}
    rows = []
    for fact, (_, rel) in FACTS.items():
        acc = [res[f"{fact}|{lab}"]["ba"] for lab in LABELS]
        emb, best = acc[0], max(acc)
        bar = emb + 0.9 * (best - emb)
        readable = next(LABELS[k] for k in range(len(LABELS)) if acc[k] >= bar)
        rk = LABELS.index(readable) - 1  # layer number, -1 = embedding
        if rel:
            verdicts[fact] = 3 <= rk <= 9 and best - emb >= 0.10
        else:
            verdicts[fact] = best - emb <= 0.02
        rows.append((fact, rel, acc, readable, res[f"{fact}|raw input"]["ba"],
                     max(res[f"{fact}|{lab}"]["shuffled"] for lab in LABELS)))
    n_stage2 = sum(verdicts[f] for f, (_, rel) in FACTS.items() if rel)
    h1 = n_stage2 >= 3
    lines += ["## Headline", "",
              f"- Relational facts readable only in stage 2 (layers 3-9, embedding ≥ 10 points below best): "
              f"**{n_stage2} of 4**. H1 **{'holds' if h1 else 'fails'}**.",
              f"- Sanity (pawn rank readable at the embedding): **{'passes' if verdicts['pawn rank'] else 'fails'}**.", ""]
    for fact, rel, acc, readable, raw, shuf in rows:
        lines.append(f"- {fact}: embedding {acc[0]:.0%}, best {max(acc):.0%} ({LABELS[int(np.argmax(acc))]}), "
                     f"readable at **{readable}**; raw input {raw:.0%}; best shuffled {shuf:.0%}."
                     + ("" if not rel else f" Stage 2: {'yes' if verdicts[fact] else 'no'}."))
    lines += ["", "## Every point (balanced accuracy)", "",
              "| point | " + " | ".join(FACTS) + " |", "|---|" + "--:|" * len(FACTS)]
    lines.append("| raw input | " + " | ".join(f"{res[f'{f}|raw input']['ba']:.0%}" for f in FACTS) + " |")
    for lab in LABELS:
        lines.append(f"| {lab} | " + " | ".join(f"{res[f'{f}|{lab}']['ba']:.0%}" for f in FACTS) + " |")
    test = data["test"]
    lines += ["", "Base rates on the test side: " + "; ".join(
        f"{f}: " + ", ".join(f"{v}: {c}" for v, c in zip(*np.unique(data['y_' + f][np.isin(data['set'], list(s)) & test],
                                                                     return_counts=True)))
        for f, (s, _) in FACTS.items() if f != "pawn rank") + "."]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
