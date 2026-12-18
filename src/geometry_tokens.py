"""Experiment 3b: when does a piece's own square learn about the others?

Experiment 3 probes pooled features (mean and max over all 64 squares), so a
relation counts as "readable" as soon as both pieces' facts sit anywhere in
the stream, even on different squares. PR #14's two-stage picture is about
something narrower: when information reaches *other* squares. This
follow-up asks it directly, with one square per fact.

THE PLAN, committed before this script was run.

Same positions, labels, split, probe and C grid as experiment 3
(geometry_probes.py). Features: the residual stream at ONE token, the
"reader" square, which on its own does not determine the fact:
  - square rule (KPvK): the pawn's square (it must learn where Black's king is);
  - king distance (both sets): White's king's square (must learn where Black's is);
  - opposition (both sets): White's king's square;
  - passed pawn (KPvKP): White's pawn's square (must learn about Black's pawns);
  - pawn rank (both sets), the local check: the pawn's own square.
Points: embedding and layers 0-14. Control: shuffled labels at every point.

Readable layer: first point reaching embedding + 90% of the way to best
(as in experiment 3).

Bars:
  "spread" for a relational fact: readable layer in 3..9 AND the
  embedding is >= 10 points below best.
  H3b holds if >= 3 of the 4 relational facts are "spread".
  Local check: pawn rank on the pawn's square within 2 points of best at
  the embedding.

Prior: 45%. Experiment 3 found relations readable from pooled features at
layer 0, and layer 0 has attention, so single squares may also know them
early.

    uv run --group interp src/geometry_tokens.py   # appends to reports/geometry_probes.md
"""

from __future__ import annotations

import json

import chess
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geometry_probes import FACTS, LABELS, N, OUT, POINTS, REPORT, labels, probe
from net import LeelaNet, square_token
from queen_probe import group_key, is_test
from sampling import sample_cohort

DATA = OUT / "tokens.npz"
RESULTS = OUT / "tokens.json"
READER = {"square rule": "pawn", "king distance": "wking", "opposition": "wking", "passed pawn": "pawn",
          "pawn rank": "pawn"}


@torch.no_grad()
def build(net: LeelaNet) -> dict:
    if DATA.exists():
        d = np.load(DATA, allow_pickle=True)
        return {k: d[k] for k in d.files}
    boards, sets = [], []
    for sig in ("KPvK", "KPvKP"):
        bs = sample_cohort(sig, N, seed=13)
        boards += bs
        sets += [sig] * len(bs)
    idx = {"pawn": [], "wking": []}
    for b in boards:
        wp = next(iter(b.pieces(chess.PAWN, chess.WHITE)))
        idx["pawn"].append(square_token(wp, b.turn == chess.WHITE))
        idx["wking"].append(square_token(b.king(chess.WHITE), b.turn == chess.WHITE))
    idx = {k: np.array(v) for k, v in idx.items()}
    feats = {(p, r): [] for p in POINTS for r in idx}
    for start in range(0, len(boards), 64):
        chunk = boards[start:start + 64]
        with net._capture(POINTS) as store:
            net.model(net.inputs(chunk))
        rows = np.arange(len(chunk))
        for p in POINTS:
            x = store[p].reshape(len(chunk), 64, 768).float().numpy()
            for r in idx:
                feats[(p, r)].append(x[rows, idx[r][start:start + 64]].astype(np.float16))
        print(f"features {start + len(chunk)}/{len(boards)}", end="\r", flush=True)
    data = {f"{p.replace('/', '|')}@{r}": np.concatenate(v) for (p, r), v in feats.items()}
    lab = [labels(b) for b in boards]
    for fact in FACTS:
        data["y_" + fact] = np.array([x[fact] for x in lab])
    data["set"] = np.array(sets)
    data["test"] = np.array([is_test(group_key(b)) for b in boards])
    np.savez(DATA, **data)
    return data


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
        for p, label in zip(POINTS, LABELS):
            name = f"{fact}|{label}"
            if name in res:
                continue
            X = data[f"{p.replace('/', '|')}@{READER[fact]}"].astype(np.float32)
            model = probe(X[tr], y[tr])
            ba = balanced_accuracy_score(y[te], model.predict(X[te]))
            c = model.best_params_["logisticregression__C"]
            shuf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
            sba = balanced_accuracy_score(y[te], shuf.fit(X[tr], y[tr][perm]).predict(X[te]))
            res[name] = {"ba": float(ba), "shuffled": float(sba)}
            RESULTS.write_text(json.dumps(res))
            print(f"{name}: {ba:.3f} (shuffled {sba:.3f})", flush=True)
    report(res)


def report(res) -> None:
    pooled = json.loads((OUT / "results.json").read_text())
    verdicts, rows = {}, []
    for fact, (_, rel) in FACTS.items():
        acc = [res[f"{fact}|{lab}"]["ba"] for lab in LABELS]
        emb, best = acc[0], max(acc)
        readable = next(LABELS[k] for k in range(len(LABELS)) if acc[k] >= emb + 0.9 * (best - emb))
        rk = LABELS.index(readable) - 1
        verdicts[fact] = (3 <= rk <= 9 and best - emb >= 0.10) if rel else best - emb <= 0.02
        rows.append((fact, rel, acc, readable))
    n = sum(verdicts[f] for f, (_, rel) in FACTS.items() if rel)
    lines = ["", "## Follow-up (3b): one square at a time", "",
             "Pre-registered in `src/geometry_tokens.py` before it ran. Same positions and probes, but features from "
             "one \"reader\" square that can't know the fact on its own (pawn's square for square rule, passed pawn "
             "and pawn rank; White king's square for king distance and opposition).", "",
             f"- Relational facts that reach the reader square only in layers 3-9: **{n} of 4**. H3b "
             f"**{'holds' if n >= 3 else 'fails'}**.",
             f"- Local check (pawn rank on the pawn's square at the embedding): "
             f"**{'passes' if verdicts['pawn rank'] else 'fails'}**.", ""]
    for fact, rel, acc, readable in rows:
        lines.append(f"- {fact}: embedding {acc[0]:.0%}, layer 0 {acc[1]:.0%}, best {max(acc):.0%} "
                     f"({LABELS[int(np.argmax(acc))]}), readable at **{readable}**"
                     + (f"; spread: {'yes' if verdicts[fact] else 'no'}." if rel else "."))
    lines += ["", "| point | " + " | ".join(f"{f} (square / pooled)" for f in FACTS) + " |",
              "|---|" + "--:|" * len(FACTS)]
    for lab in LABELS:
        lines.append(f"| {lab} | " + " | ".join(f"{res[f'{f}|{lab}']['ba']:.0%} / {pooled[f'{f}|{lab}']['ba']:.0%}"
                                               for f in FACTS) + " |")
    with REPORT.open("a") as f:
        f.write("\n".join(lines) + "\n")
    print("appended")


if __name__ == "__main__":
    main()
