"""Experiment 4: attention heads in layers 3-9 that link pieces across the board.

PR #14 found that information spreads between squares in layers 3-9, and
only attention moves information between squares. Which heads carry the
relations a pawn or rook ending needs, and does the verdict depend on them?

THE PLAN, committed before any position was generated or head scored.

Positions: fresh quiet positions (sampling.py, seed 17), 2,000 KPvK and
2,000 KRvK, either side to move, rule-50 counter 0, cursed results dropped.
The first 1,000 of each are discovery (used to score heads and compute mean
head outputs); the other 1,000 are held out.

Relations (query token attends to key token; scored both ways, max taken):
  - "pawn-king": White's pawn and Black's king (KPvK);
  - "pawn-promotion": White's pawn and its promotion square (KPvK);
  - "rook-king": the rook and the lone king (KRvK).
Head score: mean attention weight between the two tokens over discovery
positions (uniform attention would be 1/64 = 0.016). Candidates: the 7 x 24 =
168 heads of layers 3-9.

Ablation: mean-ablate a head (replace its output, per token, by its mean
over the discovery positions of that signature), for the 5 top-scoring heads
of a relation at once. Measured on held-out positions of that relation's
signature:
  - effect = mean total variation distance between the value head's
    win/draw/loss before and after;
  - verdict flips (argmax changes), and accuracy against the tablebase.
Control: 50 random sets of 5 heads from layers 3-9 (seed 0), same measure.
Cross-check (no bar): each relation's heads ablated on the other signature.

Pass bar per relation: the top-5 effect is above the 95th percentile of the
random sets AND at least twice their mean. H1 holds if at least 2 of the 3
relations pass.

Prior: 40%. Redundancy across heads could make 5 heads not enough.

ADDED before running, after experiment 3 (PR #17) found these relations
readable by layer 0-1: an "early" arm with the same procedure over the 72
heads of layers 0-2. Top 5 early heads per relation vs 20 random sets of 5
early heads (seed 1). Early pass: effect above the largest of the 20 random
sets AND at least twice their mean. Reported next to H1, not part of it.

    uv run --group interp src/head_ablation.py   # writes reports/head_ablation.md
"""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import torch

from net import LeelaNet, _named_output, square_token
from sampling import sample_cohort
from steering import CLASSES
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "head_ablation"
STATE = OUT / "state.json"
REPORT = ROOT / "reports" / "head_ablation.md"
LAYERS = list(range(0, 10))  # scored and averaged; main candidates are 3-9
HEADS = [(L, h) for L in range(3, 10) for h in range(24)]
EARLY = [(L, h) for L in range(0, 3) for h in range(24)]
N_RANDOM_EARLY = 20
N, N_DISC, TOP, N_RANDOM = 2000, 1000, 5, 50
RELATIONS = {"pawn-king": "KPvK", "pawn-promotion": "KPvK", "rook-king": "KRvK"}


def positions(sig: str, tb: Tablebase) -> list[str]:
    out = []
    for b in sample_cohort(sig, N + 500, seed=17):
        if len(out) == N:
            break
        if tb.wdl(b) in (1, -1):
            continue
        out.append(b.fen())
    return out


def tokens(rel: str, b: chess.Board) -> tuple[int, int]:
    w = b.turn == chess.WHITE
    if rel == "rook-king":
        rook = next(iter(b.pieces(chess.ROOK, chess.WHITE) | b.pieces(chess.ROOK, chess.BLACK)))
        lone = b.king(not b.color_at(rook))
        return square_token(rook, w), square_token(lone, w)
    pawn = next(iter(b.pieces(chess.PAWN, chess.WHITE)))
    other = b.king(chess.BLACK) if rel == "pawn-king" else chess.square(chess.square_file(pawn), 7)
    return square_token(pawn, w), square_token(other, w)


@torch.no_grad()
def attention_and_means(net, fens):
    """Per head: attention matrices are too big to keep, so return per-position
    (24 x 64 x 64) per layer lazily via a generator of batches, and mean head
    outputs (layers, 24, 64, 32)."""
    names = [f"encoder{L}/mha/QK/softmax" for L in LAYERS] + [f"encoder{L}/mha/QKV/matmul" for L in LAYERS]
    sums = np.zeros((len(LAYERS), 24, 64, 32))
    for start in range(0, len(fens), 64):
        boards = [chess.Board(f) for f in fens[start:start + 64]]
        with net._capture(names) as store:
            net.model(net.inputs(boards))
        for k, L in enumerate(LAYERS):
            sums[k] += store[f"encoder{L}/mha/QKV/matmul"].float().numpy().sum(0)
        yield boards, {L: store[f"encoder{L}/mha/QK/softmax"].float().numpy() for L in LAYERS}
    attention_and_means.means = (sums / len(fens)).astype(np.float32)


@torch.no_grad()
def run(net, boards, ablate: list[tuple[int, int]], means: np.ndarray) -> np.ndarray:
    modules = dict(net.model.named_modules())
    by_layer = {}
    for L, h in ablate:
        by_layer.setdefault(L, []).append(h)
    hooks = []
    for L, hs in by_layer.items():
        m = torch.from_numpy(means[LAYERS.index(L)])

        def hook(_mod, _i, out, hs=hs, m=m):
            out = out.clone()
            for h in hs:
                out[:, h] = m[h].to(out.dtype)
            return out
        hooks.append(modules[f"encoder{L}/mha/QKV/matmul"].register_forward_hook(hook))
    try:
        res = []
        for start in range(0, len(boards), 128):
            res.append(_named_output(net.model(net.inputs(boards[start:start + 128])), "wdl").float().numpy())
    finally:
        for h in hooks:
            h.remove()
    return np.concatenate(res)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    net = LeelaNet()
    with Tablebase() as tb:
        if "fens" not in state:
            state["fens"] = {s: positions(s, tb) for s in ("KPvK", "KRvK")}
            STATE.write_text(json.dumps(state))
        fens = state["fens"]
        truth = {s: np.array([int(tb.result(chess.Board(f))) for f in fens[s][N_DISC:]]) for s in fens}
    means, scores = {}, {}
    for sig in ("KPvK", "KRvK"):
        rels = [r for r, s in RELATIONS.items() if s == sig]
        acc = {r: np.zeros((len(LAYERS), 24)) for r in rels}
        for boards, att in attention_and_means(net, fens[sig][:N_DISC]):
            for r in rels:
                tk = [tokens(r, b) for b in boards]
                for k, L in enumerate(LAYERS):
                    a = att[L]
                    for i, (p, q) in enumerate(tk):
                        acc[r][k] += np.maximum(a[i, :, p, q], a[i, :, q, p])
        means[sig] = attention_and_means.means
        for r in rels:
            scores[r] = acc[r] / N_DISC
    rng = np.random.default_rng(0)
    random_sets = [[HEADS[i] for i in rng.choice(len(HEADS), TOP, replace=False)] for _ in range(N_RANDOM)]
    results = {}
    held = {s: [chess.Board(f) for f in fens[s][N_DISC:]] for s in fens}
    base = {s: run(net, held[s], [], means[s]) for s in held}

    def effect(sig, heads):
        w = run(net, held[sig], heads, means[sig])
        tvd = 0.5 * np.abs(w - base[sig]).sum(1)
        v0 = np.array([int(CLASSES[i]) for i in base[sig].argmax(1)])
        v1 = np.array([int(CLASSES[i]) for i in w.argmax(1)])
        return {"tvd": float(tvd.mean()), "flips": float((v0 != v1).mean()),
                "acc_before": float((v0 == truth[sig]).mean()), "acc_after": float((v1 == truth[sig]).mean())}

    rand_eff = {s: [effect(s, hs) for hs in random_sets] for s in held}
    print("random done", flush=True)
    for r, sig in RELATIONS.items():
        main_scores = scores[r][3:].ravel()
        order = np.argsort(-main_scores)[:TOP]
        top = [(3 + int(i // 24), int(i % 24)) for i in order]
        other = "KRvK" if sig == "KPvK" else "KPvK"
        results[r] = {"heads": top, "scores": [float(main_scores[i]) for i in order],
                      "effect": effect(sig, top), "cross": effect(other, top)}
        print(r, top, results[r]["effect"], flush=True)
    rng1 = np.random.default_rng(1)
    early_sets = [[EARLY[i] for i in rng1.choice(len(EARLY), TOP, replace=False)] for _ in range(N_RANDOM_EARLY)]
    early_rand = {s: [effect(s, hs) for hs in early_sets] for s in held}
    early = {}
    for r, sig in RELATIONS.items():
        es = scores[r][:3].ravel()
        order = np.argsort(-es)[:TOP]
        top = [(int(i // 24), int(i % 24)) for i in order]
        early[r] = {"heads": top, "scores": [float(es[i]) for i in order], "effect": effect(sig, top)}
        print("early", r, top, early[r]["effect"], flush=True)
    STATE.write_text(json.dumps({**state, "results": results, "rand": rand_eff, "early": early,
                                 "early_rand": early_rand, "scores": {r: scores[r].tolist() for r in scores}}))
    report(results, rand_eff, scores, early, early_rand)


def report(results, rand_eff, scores, early, early_rand) -> None:
    lines = ["# Experiment 4: attention heads that link pieces, ablated", "",
             "Generated by `uv run --group interp src/head_ablation.py`; plan and pass bars in its docstring, "
             "committed before running. Effect = mean change (total variation) of the value head's win/draw/loss "
             "on 1,000 held-out positions when 5 heads are mean-ablated.", ""]
    passes = 0
    rows = []
    for r, sig in RELATIONS.items():
        rt = np.array([e["tvd"] for e in rand_eff[sig]])
        e = results[r]["effect"]
        ok = e["tvd"] > np.percentile(rt, 95) and e["tvd"] >= 2 * rt.mean()
        passes += ok
        rows.append((r, sig, e, rt, ok))
    lines += ["## Headline", "", f"- Relations whose top-5 heads beat random head sets: **{passes} of 3**. "
              f"H1 **{'holds' if passes >= 2 else 'fails'}**.", ""]
    for r, sig, e, rt, ok in rows:
        hs = ", ".join(f"L{L}H{h} ({s:.2f})" for (L, h), s in zip(results[r]["heads"], results[r]["scores"]))
        rf = [x["flips"] for x in rand_eff[sig]]
        lines.append(f"- **{r}** ({sig}): heads {hs}. Effect {e['tvd']:.3f} vs random mean {rt.mean():.3f} "
                     f"(95th pct {np.percentile(rt, 95):.3f}); verdict flips {e['flips']:.1%} vs random "
                     f"{np.mean(rf):.1%}; accuracy {e['acc_before']:.1%} → {e['acc_after']:.1%}. "
                     f"**{'pass' if ok else 'fail'}**. On the other signature: effect {results[r]['cross']['tvd']:.3f}.")
    lines += ["", "## Early arm (layers 0-2, added after experiment 3)", ""]
    for r, sig in RELATIONS.items():
        rt = np.array([x["tvd"] for x in early_rand[sig]])
        e = early[r]["effect"]
        ok = e["tvd"] > rt.max() and e["tvd"] >= 2 * rt.mean()
        hs = ", ".join(f"L{L}H{h} ({s:.2f})" for (L, h), s in zip(early[r]["heads"], early[r]["scores"]))
        lines.append(f"- **{r}** ({sig}): heads {hs}. Effect {e['tvd']:.3f} vs random early sets mean "
                     f"{rt.mean():.3f} (max {rt.max():.3f}); flips {e['flips']:.1%}; accuracy "
                     f"{e['acc_before']:.1%} → {e['acc_after']:.1%}. **{'pass' if ok else 'fail'}**.")
    lines += ["", "## Head scores", "", "Mean attention between the two tokens (max of both directions), best head "
              "per layer.", "", "| relation | " + " | ".join(f"L{L}" for L in LAYERS) + " |",
              "|---|" + "--:|" * len(LAYERS)]
    for r in RELATIONS:
        s = scores[r]
        lines.append(f"| {r} | " + " | ".join(f"H{int(s[k].argmax())} {s[k].max():.2f}" for k in range(len(LAYERS))) + " |")
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
