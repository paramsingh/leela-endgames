"""Queen endings, part 2: where does the network build up the result it gets right?

PR #13 probed the residual stream for the tablebase result in 25,000
pieces-vs-queen positions. On ordinary positions probe accuracy climbs from
~82% (embedding) to ~97% (layer 14). This asks where that climb happens, and
which squares carry the result, on positions the value head gets RIGHT.

THE PLAN, committed before step 1's per-signature numbers or any patching
was computed. (PR #13's overall per-layer accuracies are already known; the
breakdown on head-right positions by signature, and everything in step 2, is
not.)

Data: PR #13's positions, split, probes and cached activations
(results/queen_probe). "Head-right" = test positions where the value head's
argmax equals the tablebase result.

STEP 1, find the jumps.
  - Per point (embedding, layers 0-14), probe accuracy on head-right test
    positions, overall and per signature, with Wilson 95% intervals. These
    are PR #13's probes, unchanged.
  - Gain of each layer = its accuracy minus the previous point's, with a
    paired bootstrap 95% interval (2,000 resamples).
  - Jump layers: the two layers with the largest gain whose interval is
    above 0. Non-jump control layer: the layer from 5 to 13 with the smallest
    gain.
  - Per signature, the "readable" layer: the first point whose accuracy is at
    least embedding + 90% of (layer 14 - embedding).

STEP 2, patch.
  Pairs. From head-right test positions (shuffled, seed 0), make one-square
  edits: move one piece (kings included) to an adjacent empty square. Keep an
  edit if the new position is legal, quiet (no check, no captures, like the
  originals), not decided by the 50-move rule, and the value head gets it
  right too. A "result pair" changes the tablebase result; a "control pair"
  doesn't. Up to 15 of each per signature (150 + 150), one of each per base
  position at most.

  Patching. Run the network on A with the residual stream at one point
  overwritten, for chosen squares, by B's values at the same point (same side
  to move, so tokens line up). Points: embedding and each layer's output
  (after its second layer norm: what the next layer reads).
    - Group patches at every point: (a) the two edited squares, (b) every
      other square, (c) all squares (sanity: must reproduce B).
    - Single-square patches, all 64 squares, at the two jump layers, the
      non-jump layer and layer 14.

  Measures, on the value head's win/draw/loss (and the layer-14 probe, retrained
  with PR #13's settings, when the patch point is at or before layer 14):
    - for result pairs, the fraction of the way to B: (P(r_B) after patch -
      P_A(r_B)) / (P_B(r_B) - P_A(r_B)), where r_B is B's result; and whether
      the argmax flips to r_B;
    - for all pairs, how far the output moves: total variation distance
      between the patched output and A's.

  Square categories (from A's board, side-to-move's view): edited-from,
  edited-to, our king, their king, the queen, other pieces, empty squares.

Hypotheses and pass bars, fixed now:
  H1 (hand-off at a jump). At the embedding the edited squares carry
     everything (it is per-square). The "hand-off layer" is the first point
     where patching the two edited squares moves A less than half way to B
     (median over result pairs). H1 passes if the hand-off layer is a jump
     layer or within one layer of one.
  H2 (the result gathers on kings and queen). At layer 14, the mean
     single-square fraction on king and queen squares is at least twice the
     mean on empty squares, and the paired bootstrap 95% interval of the
     difference is above 0.
  Control. At each point, the edited-squares patch must move result pairs'
     output (total variation) at least twice as much as control pairs'. Points
     that fail are flagged: there the patch effect isn't about the result.

My prior: the result is readable early (layers 0-4), the edited squares hand
off within the first few layers, and by the end it sits mostly on the kings
and the queen. About 50% on H1, 65% on H2.

    uv run --group interp src/queen_trace.py   # writes reports/queen_trace.md
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import chess
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from net import LeelaNet, _named_output, square_token
from queen_probe import CLASSES, OUT, POSITIONS, PROBES, SIGNATURES
from sampling import is_quiet
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
FEATURES = OUT / "features.npz"
PAIRS = OUT / "trace_pairs.jsonl"
PATCHES = OUT / "trace_patches.npz"
REPORT = ROOT / "reports" / "queen_trace.md"

POINTS = ["ip_add_gate"] + [f"encoder{layer}/ln2" for layer in range(15)]
LABELS = ["embedding"] + [f"layer {layer}" for layer in range(15)]
PER_SIG = 15
BOOT = 2000
CATS = ["edited-from", "edited-to", "our king", "their king", "queen", "other piece", "empty"]


# --- step 1 ------------------------------------------------------------------------

def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def step1(rows, y, test, head) -> dict:
    probes = json.loads(PROBES.read_text())
    yt = y[test]
    right = head[test] == yt
    sig = np.array([r["signature"] for r in rows])[test]
    acc = {lab: (np.array(probes[lab]["pred_test"]) == yt)[right] for lab in LABELS}
    rng = np.random.default_rng(0)
    n = right.sum()
    idx = rng.integers(0, n, size=(BOOT, n))
    gains = {}
    for prev, lab in zip(LABELS, LABELS[1:]):
        d = acc[lab].astype(float) - acc[prev].astype(float)
        g = d[idx].mean(1)
        gains[lab] = (float(d.mean()), float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5)))
    ranked = sorted((lab for lab in gains if gains[lab][1] > 0), key=lambda lab: -gains[lab][0])
    jumps = ranked[:2]
    mid = [f"layer {k}" for k in range(5, 14)]
    nonjump = min(mid, key=lambda lab: gains[lab][0])
    per_sig = {}
    for s in SIGNATURES:
        m = sig[right] == s
        accs = {lab: float(acc[lab][m].mean()) for lab in LABELS}
        cis = {lab: wilson(int(acc[lab][m].sum()), int(m.sum())) for lab in LABELS}
        bar = accs["embedding"] + 0.9 * (accs["layer 14"] - accs["embedding"])
        readable = next(lab for lab in LABELS if accs[lab] >= bar)
        per_sig[s] = {"n": int(m.sum()), "acc": accs, "ci": cis, "readable": readable}
    overall = {lab: (float(acc[lab].mean()), wilson(int(acc[lab].sum()), int(n))) for lab in LABELS}
    return {"overall": overall, "gains": gains, "jumps": jumps, "nonjump": nonjump, "per_sig": per_sig,
            "n_right": int(n)}


# --- step 2: pairs -----------------------------------------------------------------

def neighbours(sq: int) -> list[int]:
    return [t for t in chess.SQUARES if chess.square_distance(sq, t) == 1]


def edits(b: chess.Board) -> list[tuple[chess.Board, int, int]]:
    out = []
    for sq, piece in b.piece_map().items():
        for to in neighbours(sq):
            if b.piece_at(to) is not None:
                continue
            e = b.copy(stack=False)
            e.remove_piece_at(sq)
            e.set_piece_at(to, piece)
            e.ep_square = None
            if e.is_valid() and not e.is_game_over() and is_quiet(e):
                out.append((e, sq, to))
    return out


def make_pairs(rows, y, test, head, net: LeelaNet) -> list[dict]:
    if PAIRS.exists():
        return [json.loads(line) for line in PAIRS.open()]
    order = [i for i in range(len(rows)) if test[i] and head[i] == y[i]]
    random.Random(0).shuffle(order)
    need = {(s, kind): PER_SIG for s in SIGNATURES for kind in ("result", "control")}
    pairs = []
    with Tablebase() as tb:
        for i in order:
            s = rows[i]["signature"]
            if need[(s, "result")] == 0 and need[(s, "control")] == 0:
                continue
            a = chess.Board(rows[i]["fen"])
            cands = []
            for e, frm, to in edits(a):
                if tb.wdl(e) in (1, -1):
                    continue
                cands.append((e, frm, to, int(tb.result(e))))
            if not cands:
                continue
            wdl = net.wdl([c[0] for c in cands])
            ok = [c for c, w in zip(cands, wdl) if CLASSES[int(w.argmax())] == c[3]]
            rng = random.Random(i)
            for kind in ("result", "control"):
                if need[(s, kind)] == 0:
                    continue
                pool = [c for c in ok if (c[3] != y[i]) == (kind == "result")]
                if pool:
                    e, frm, to, r = rng.choice(pool)
                    pairs.append({"signature": s, "kind": kind, "a": a.fen(), "b": e.fen(), "from": frm, "to": to,
                                  "r_a": int(y[i]), "r_b": r})
                    need[(s, kind)] -= 1
            if not any(need.values()):
                break
    with PAIRS.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    return pairs


# --- step 2: patching --------------------------------------------------------------

def category(a: chess.Board, sq: int, frm: int, to: int) -> str:
    if sq == frm:
        return "edited-from"
    if sq == to:
        return "edited-to"
    p = a.piece_at(sq)
    if p is None:
        return "empty"
    if p.piece_type == chess.KING:
        return "our king" if p.color == a.turn else "their king"
    if p.piece_type == chess.QUEEN:
        return "queen"
    return "other piece"


@torch.no_grad()
def patched_run(net: LeelaNet, a: chess.Board, b: chess.Board, jobs: list[tuple[int, list[int]]]):
    """jobs: (point index, squares to take from b). Returns wdl (n, 3) and
    pooled layer-14 features (n, 1536) for each job, plus A's and B's."""
    modules = dict(net.model.named_modules())
    # B's activations at every point
    store = {}
    hooks = [modules[p].register_forward_hook(lambda _m, _i, out, p=p: store.__setitem__(p, out.detach().clone()))
             for p in POINTS]
    try:
        net.model(net.inputs([b]))
    finally:
        for h in hooks:
            h.remove()
    src = {p: store[p].reshape(1, 64, 768) for p in POINTS}
    n = len(jobs) + 2  # last two rows: plain A, plain B
    masks = {p: torch.zeros(n, 64, dtype=torch.bool) for p in POINTS}
    white = a.turn == chess.WHITE
    for row, (k, squares) in enumerate(jobs):
        for sq in squares:
            masks[POINTS[k]][row, square_token(sq, white)] = True
    masks[POINTS[0]][n - 1, :] = True  # row n-1 is B: patch everything at the embedding

    def patcher(p):
        def hook(_m, _i, out):
            if not masks[p].any():
                return None
            view = out.reshape(n, 64, 768).clone()
            m = masks[p]
            view[m] = src[p].expand(n, 64, 768)[m].to(view.dtype)
            return view.reshape(out.shape)
        return hook

    last = {}
    hs = [modules[p].register_forward_hook(patcher(p)) for p in POINTS]
    hs.append(modules[POINTS[-1]].register_forward_hook(lambda _m, _i, out: last.__setitem__("x", out.detach())))
    try:
        out = net.model(net.inputs([a] * n))
    finally:
        for h in hs:
            h.remove()
    wdl = _named_output(out, "wdl").float().numpy()
    x = last["x"].reshape(n, 64, 768).float().numpy()
    pooled = np.concatenate([x.mean(1), x.max(1)], axis=1)
    return wdl, pooled


def layer14_probe(rows, y, test):
    data = np.load(FEATURES)
    X = data["encoder14|ln2"][~test].astype(np.float32)
    C = json.loads(PROBES.read_text())["layer 14"]["C"]
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X, y[~test])


def run_patches(pairs, sweep: list[int], net: LeelaNet, probe) -> dict:
    if PATCHES.exists():
        return dict(np.load(PATCHES, allow_pickle=True))
    G = len(POINTS)
    out = {k: [] for k in ("group", "group_probe", "single", "single_probe", "a", "b", "a_probe", "b_probe")}
    for t, p in enumerate(pairs):
        a, b = chess.Board(p["a"]), chess.Board(p["b"])
        edited = [p["from"], p["to"]]
        others = [s for s in chess.SQUARES if s not in edited]
        jobs = []
        for k in range(G):
            jobs += [(k, edited), (k, others), (k, list(chess.SQUARES))]
        for k in sweep:
            jobs += [(k, [s]) for s in chess.SQUARES]
        wdl, pooled = patched_run(net, a, b, jobs)
        probs = probe.predict_proba(pooled)
        ng = 3 * G
        out["group"].append(wdl[:ng].reshape(G, 3, 3))
        out["group_probe"].append(probs[:ng].reshape(G, 3, 3))
        out["single"].append(wdl[ng:-2].reshape(len(sweep), 64, 3))
        out["single_probe"].append(probs[ng:-2].reshape(len(sweep), 64, 3))
        out["a"].append(wdl[-2])
        out["b"].append(wdl[-1])
        out["a_probe"].append(probs[-2])
        out["b_probe"].append(probs[-1])
        print(f"patched {t + 1}/{len(pairs)}", end="\r", flush=True)
    res = {k: np.stack(v) for k, v in out.items()}
    res["sweep"] = np.array(sweep)
    np.savez(PATCHES, **res)
    return res


# --- analysis ----------------------------------------------------------------------

def head_index(r: int) -> int:
    return CLASSES.index(r)


def main() -> None:
    rows = [json.loads(line) for line in POSITIONS.open()]
    y = np.array([r["truth"] for r in rows])
    test = np.array([r["test"] for r in rows])
    wdl = np.load(FEATURES)["wdl"]
    head = np.array([CLASSES[i] for i in wdl.argmax(1)])
    s1 = step1(rows, y, test, head)
    print("jumps", s1["jumps"], "non-jump", s1["nonjump"], flush=True)
    net = LeelaNet()
    pairs = make_pairs(rows, y, test, head, net)
    print(Counter((p["kind"]) for p in pairs), flush=True)
    sweep_labels = sorted(set(s1["jumps"] + [s1["nonjump"], "layer 14"]), key=LABELS.index)
    sweep = [LABELS.index(lab) for lab in sweep_labels]
    probe = layer14_probe(rows, y, test)
    res = run_patches(pairs, sweep, net, probe)
    report(s1, pairs, res, sweep_labels)


def frac(patched: np.ndarray, pa: np.ndarray, pb: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Fraction of the way from A to B on P(r_B). patched: (n, ..., 3)."""
    shape = (-1,) + (1,) * (patched.ndim - 2)
    num = np.take_along_axis(patched, j.reshape(shape + (1,)) * np.ones(patched.shape[:-1] + (1,), int), -1)[..., 0]
    pa_j = pa[np.arange(len(j)), j].reshape(shape)
    pb_j = pb[np.arange(len(j)), j].reshape(shape)
    return (num - pa_j) / (pb_j - pa_j)


def tvd(patched: np.ndarray, pa: np.ndarray) -> np.ndarray:
    shape = (-1,) + (1,) * (patched.ndim - 2) + (3,)
    return 0.5 * np.abs(patched - pa.reshape(shape)).sum(-1)


def report(s1, pairs, res, sweep_labels) -> None:
    rng = np.random.default_rng(1)
    kind = np.array([p["kind"] for p in pairs])
    R, C = kind == "result", kind == "control"
    j = np.array([head_index(p["r_b"]) for p in pairs])
    pa, pb = res["a"], res["b"]
    group = res["group"]  # (pairs, points, 3 groups, 3)
    gfrac = frac(group[R], pa[R], pb[R], j[R])  # (nR, points, 3)
    gflip = group[R].argmax(-1) == j[R][:, None, None]
    gtvd = tvd(group, pa)
    pfrac = frac(res["group_probe"][R], res["a_probe"][R], res["b_probe"][R], j[R])
    sanity_b = float(np.abs(pb - res["group"][:, -1, 2]).max())  # all-squares patch at layer 14 = B

    med_edit = np.median(gfrac[:, :, 0], axis=0)
    handoff = next((LABELS[k] for k in range(len(LABELS)) if med_edit[k] < 0.5), "none")
    jump_idx = [LABELS.index(lab) for lab in s1["jumps"]]
    h1 = handoff != "none" and any(abs(LABELS.index(handoff) - k) <= 1 for k in jump_idx)

    # single squares
    single = res["single"]
    sfrac = frac(single[R], pa[R], pb[R], j[R])  # (nR, sweep, 64)
    cats = []
    for p in pairs:
        a = chess.Board(p["a"])
        cats.append([category(a, sq, p["from"], p["to"]) for sq in chess.SQUARES])
    cats = np.array(cats)
    cR = cats[R]
    cat_mean = {}
    for si, lab in enumerate(sweep_labels):
        cat_mean[lab] = {}
        for c in CATS:
            vals = [sfrac[i, si][cR[i] == c].mean() for i in range(len(cR)) if (cR[i] == c).any()]
            cat_mean[lab][c] = (float(np.mean(vals)) if vals else float("nan"), len(vals))
    # H2 at layer 14
    si14 = sweep_labels.index("layer 14")
    kq, emp = [], []
    for i in range(len(cR)):
        m_kq = np.isin(cR[i], ["our king", "their king", "queen"])
        m_e = cR[i] == "empty"
        kq.append(sfrac[i, si14][m_kq].mean())
        emp.append(sfrac[i, si14][m_e].mean())
    kq, emp = np.array(kq), np.array(emp)
    idx = rng.integers(0, len(kq), size=(BOOT, len(kq)))
    diffs = kq[idx].mean(1) - emp[idx].mean(1)
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    h2 = kq.mean() >= 2 * emp.mean() and lo > 0

    # control bar per point
    ctrl = {}
    for k, lab in enumerate(LABELS):
        r_t, c_t = gtvd[R, k, 0].mean(), gtvd[C, k, 0].mean()
        ctrl[lab] = (float(r_t), float(c_t), bool(r_t >= 2 * c_t))

    def pct(x: float) -> str:
        return "" if x != x else f"{x:.0%}"

    L = ["# Queen endings, part 2: where the network builds up the result", "",
         "Generated by `uv run --group interp src/queen_trace.py`. The plan, hypotheses and pass bars are in "
         "that file's docstring, committed before these numbers were computed. Positions, split, probes and "
         "cached activations come from PR #13 (`src/queen_probe.py`).", "",
         "## Headline", "",
         f"- Jump layers (largest probe-accuracy gains on head-right positions): **{', '.join(s1['jumps'])}**. "
         f"Non-jump control: {s1['nonjump']}.",
         f"- Hand-off (first point where patching the two edited squares moves the head less than half way "
         f"to B): **{handoff}**. H1 (hand-off at or next to a jump): **{'supported' if h1 else 'not supported'}**.",
         f"- H2 (at layer 14, king and queen squares carry ≥ 2× the effect of empty squares): "
         f"**{'supported' if h2 else 'not supported'}** (kings + queen {kq.mean():.1%} vs empty {emp.mean():.1%} "
         f"of the way per square; difference 95% CI [{lo:+.1%}, {hi:+.1%}]).",
         f"- Pairs: {R.sum()} result pairs, {C.sum()} control pairs. Sanity: patching all squares at layer 14 "
         f"reproduces B to within {sanity_b:.1e}.", "",
         "## Step 1: where the result becomes readable", "",
         f"Probe accuracy on the {s1['n_right']:,} head-right test positions (PR #13's probes). Gain = change from "
         "the previous point, paired bootstrap 95% interval.", "",
         "| point | accuracy [95% CI] | gain [95% CI] |", "|---|--:|--:|"]
    for lab in LABELS:
        a, (l_, h_) = s1["overall"][lab]
        g = s1["gains"].get(lab)
        gs = f"{g[0]:+.1%} [{g[1]:+.1%}, {g[2]:+.1%}]" if g else ""
        mark = " **(jump)**" if lab in s1["jumps"] else (" (non-jump control)" if lab == s1["nonjump"] else "")
        L.append(f"| {lab}{mark} | {a:.1%} [{l_:.1%}, {h_:.1%}] | {gs} |")
    L += ["", "Per signature (head-right test positions). *Readable*: first point reaching embedding + 90% of "
          "the way to layer 14.", "",
          "| signature | n | embedding | layer 0 | layer 4 | layer 8 | layer 14 | readable at |",
          "|---|--:|--:|--:|--:|--:|--:|---|"]
    for s, d in s1["per_sig"].items():
        a = d["acc"]
        L.append(f"| {s} | {d['n']} | {pct(a['embedding'])} | {pct(a['layer 0'])} | {pct(a['layer 4'])} | "
                 f"{pct(a['layer 8'])} | {pct(a['layer 14'])} | {d['readable']} |")
    L += ["", "## Step 2: patching", "",
          "Patch B's residual stream into A at one point, for a group of squares. *Fraction*: median over "
          "result pairs of how far P(B's result) moves from A's value toward B's (0 = no change, 1 = all the "
          "way). *Flips*: share where the head's argmax becomes B's result. *Probe*: the same fraction for the "
          "layer-14 probe. *Move, result / control*: mean total variation the edited-squares patch causes in "
          "result pairs and in control pairs (where the result doesn't change).", "",
          "| point | edited squares: fraction | flips | probe | other squares: fraction | flips | all squares: flips | move, result / control | control bar |",
          "|---|--:|--:|--:|--:|--:|--:|---|---|"]
    for k, lab in enumerate(LABELS):
        r_t, c_t, okc = ctrl[lab]
        L.append(f"| {lab} | {np.median(gfrac[:, k, 0]):.0%} | {gflip[:, k, 0].mean():.0%} | "
                 f"{np.median(pfrac[:, k, 0]):.0%} | {np.median(gfrac[:, k, 1]):.0%} | {gflip[:, k, 1].mean():.0%} | "
                 f"{gflip[:, k, 2].mean():.0%} | {r_t:.2f} / {c_t:.2f} | {'pass' if okc else 'FAIL'} |")
    L += ["", "### Single squares", "",
          "Mean fraction of the way to B from patching one square, by what stands on it in A (result pairs; n = "
          "pairs with such a square).", "",
          "| point | " + " | ".join(CATS) + " |", "|---|" + "--:|" * len(CATS)]
    for lab in sweep_labels:
        L.append(f"| {lab} | " + " | ".join(f"{cat_mean[lab][c][0]:.1%} ({cat_mean[lab][c][1]})" for c in CATS) + " |")
    by_sig = defaultdict(list)
    for i, p in enumerate(np.array(pairs)[R]):
        by_sig[p["signature"]].append(gfrac[i, :, 0])
    L += ["", "### Edited-squares fraction by signature (median over result pairs)", "",
          "| signature | pairs | embedding | layer 2 | layer 4 | layer 6 | layer 8 | layer 10 | layer 14 |",
          "|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for s in SIGNATURES:
        v = np.array(by_sig.get(s, []))
        if len(v):
            med = np.median(v, axis=0)
            L.append(f"| {s} | {len(v)} | " + " | ".join(f"{med[LABELS.index(lab)]:.0%}" for lab in
                     ["embedding", "layer 2", "layer 4", "layer 6", "layer 8", "layer 10", "layer 14"]) + " |")
    moved = Counter(chess.Board(p["a"]).piece_at(p["from"]).symbol() for p in pairs if p["kind"] == "result")
    trans = Counter((p["r_a"], p["r_b"]) for p in pairs if p["kind"] == "result")
    names = {1: "win", 0: "draw", -1: "loss"}
    L += ["", "Pieces moved in result pairs: " + ", ".join(f"{k} {v}" for k, v in moved.most_common()) + ".",
          "Result changes (A → B): " + ", ".join(f"{names[a]} → {names[b]} {v}" for (a, b), v in trans.most_common()) + "."]
    REPORT.write_text("\n".join(L) + "\n")
    print(f"\nWrote {REPORT}")


if __name__ == "__main__":
    main()
