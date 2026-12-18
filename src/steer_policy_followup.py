"""Experiment 1b: does the push that flips the value head move the policy at all?

Experiment 1 (steer_blindspots.py) flipped most blind-spot verdicts at layer 3
without improving the policy's top move. Maybe the policy head barely reacts
to the same push: the two heads would then read different things. Or maybe it
reacts, but in no useful direction.

THE PLAN, committed before this follow-up was run (experiment 1's grid on
E_train had been seen: at layer 3 flips rose with alpha while the best-move
rate stayed flat or fell).

Same data, directions and E_train / E_test as experiment 1. For each layer L
in 3..9: alpha_L = the smallest alpha in {0.5, 1, 2, 4, 8} whose flip rate on
E_train is >= 50% (if none, 8). On E_test, at (L, alpha_L), and with a random
direction of the same per-square norm:
  - value: flip rate (argmax becomes the truth); total variation of
    win/draw/loss vs unsteered;
  - policy: share of positions whose top move changes; KL divergence of the
    steered legal-move distribution from the unsteered one; Spearman rank
    correlation between steered and unsteered legal-move probabilities.

Pass bars:
  D1 (decoupling at layer 3): at layer 3, flips >= 50% while the top move
     changes in < 25% of positions.
  D2 (later layers differ): the policy's response per unit of value response
     (mean KL / mean value total variation) at layers 7-9 differs from layer
     3's by at least a factor of 2 (either way), with a bootstrap 95%
     interval of the log ratio excluding 0.
  Control: the random direction's top-move change rate at each layer is
  reported; D1 also requires the steered rate to be within 15 points of
  random's (i.e. the policy reacts to the result direction no more than to
  noise).
Prior: D1 60%, D2 50%.

    uv run --group interp src/steer_policy_followup.py   # appends to reports/steer_blindspots.md
"""

from __future__ import annotations

import json
import random

import chess
import numpy as np
from scipy.stats import spearmanr

from net import LeelaNet
from policy import legal_policy
from queen_probe import FEATURES, POSITIONS
from steer_blindspots import MEANS, N_MEANS, REPORT, RESULTS
from steering import CLASSES, class_means, random_like, steered, verdict

LAYERS = list(range(3, 10))
ALPHAS = [0.5, 1.0, 2.0, 4.0, 8.0]
BOOT = 2000


def stats(net, boards, truths, layer, vecs, base):
    flips, tv, top_change, kl, rho = [], [], [], [], []
    for s in range(0, len(boards), 64):
        b = boards[s:s + 64]
        wdl, pol = steered(net, b, layer, None if vecs is None else vecs[s:s + 64])
        flips += list(verdict(wdl) == truths[s:s + 64])
        bw, bp = base[0][s:s + 64], base[1][s:s + 64]
        tv += list(0.5 * np.abs(wdl - bw).sum(1))
        for x, p, q in zip(b, pol, bp):
            ps, qs = legal_policy(x, p), legal_policy(x, q)
            keys = list(qs)
            a = np.array([ps[k] for k in keys]) + 1e-12
            c = np.array([qs[k] for k in keys]) + 1e-12
            top_change.append(max(ps, key=ps.get) != max(qs, key=qs.get))
            kl.append(float((a * np.log(a / c)).sum()))
            rho.append(float(spearmanr(a, c)[0]) if len(keys) > 2 else 1.0)
    return {k: np.array(v, dtype=float) for k, v in
            (("flip", flips), ("tv", tv), ("top_change", top_change), ("kl", kl), ("rho", rho))}


def main() -> None:
    rows = [json.loads(line) for line in POSITIONS.open()]
    y = np.array([r["truth"] for r in rows])
    test = np.array([r["test"] for r in rows])
    head = verdict(np.load(FEATURES)["wdl"])
    net = LeelaNet()
    means = class_means(net, [], np.array([]), LAYERS, MEANS)
    assert N_MEANS
    k = {int(c): j for j, c in enumerate(CLASSES)}
    E_tr = [i for i in range(len(rows)) if head[i] != y[i] and not test[i]]
    E_te = [i for i in range(len(rows)) if head[i] != y[i] and test[i]]
    random.Random(0)

    def vecs_for(idx, L):
        return np.stack([means[L][k[int(y[i])]] - means[L][k[int(head[i])]] for i in idx])

    btr = [chess.Board(rows[i]["fen"]) for i in E_tr]
    bte = [chess.Board(rows[i]["fen"]) for i in E_te]
    state = json.loads(RESULTS.read_text())
    fu = state.get("followup", {})
    if "alphas" not in fu:
        alphas = {}
        for L in LAYERS:
            v = vecs_for(E_tr, L)
            alphas[L] = 8.0
            for a in ALPHAS:
                f = []
                for s in range(0, len(btr), 64):
                    wdl, _ = steered(net, btr[s:s + 64], L, a * v[s:s + 64])
                    f += list(verdict(wdl) == y[E_tr][s:s + 64])
                if np.mean(f) >= 0.5:
                    alphas[L] = a
                    break
            print(f"L{L} alpha {alphas[L]}", flush=True)
        fu["alphas"] = alphas
    alphas = {int(L): a for L, a in fu["alphas"].items()}
    base = [], []
    for s in range(0, len(bte), 64):
        w, p = steered(net, bte[s:s + 64], None, None)
        base[0].append(w)
        base[1].append(p)
    base = (np.concatenate(base[0]), np.concatenate(base[1]))
    per = {}
    for L in LAYERS:
        v = alphas[L] * vecs_for(E_te, L)
        per[L] = {"steer": stats(net, bte, y[E_te], L, v, base),
                  "random": stats(net, bte, y[E_te], L, random_like(v, np.random.default_rng(L)), base)}
        print(f"L{L}: flip {per[L]['steer']['flip'].mean():.2f} top change {per[L]['steer']['top_change'].mean():.2f} "
              f"kl {per[L]['steer']['kl'].mean():.3f}", flush=True)
    rng = np.random.default_rng(1)
    s3 = per[3]["steer"]
    d1 = (s3["flip"].mean() >= 0.5 and s3["top_change"].mean() < 0.25
          and abs(s3["top_change"].mean() - per[3]["random"]["top_change"].mean()) <= 0.15)
    n = len(bte)
    idx = rng.integers(0, n, size=(BOOT, n))

    def ratio(st, ix):
        return st["kl"][ix].mean(-1) / np.maximum(st["tv"][ix].mean(-1), 1e-9)
    late = []
    for L in (7, 8, 9):
        lr = np.log(ratio(per[L]["steer"], idx)) - np.log(ratio(s3, idx))
        late.append((L, float(np.log(ratio(per[L]["steer"], np.arange(n)[None])[0]) - np.log(ratio(s3, np.arange(n)[None])[0])),
                     float(np.percentile(lr, 2.5)), float(np.percentile(lr, 97.5))))
    d2 = all(abs(m) >= np.log(2) and (lo > 0 or hi < 0) for _, m, lo, hi in late)
    lines = ["", "## Follow-up (1b): does the same push move the policy?", "",
             "Pre-registered in `src/steer_policy_followup.py` before it ran. Per layer, the smallest alpha that flips "
             "≥ 50% of E_train; measured on E_test against unsteered, with a same-norm random direction as control.", "",
             f"- D1 (decoupling at layer 3: flips ≥ 50%, top move changes < 25%, within 15 points of random): "
             f"**{'passes' if d1 else 'fails'}**.",
             f"- D2 (policy response per unit value response at layers 7-9 differs from layer 3 by ≥ 2×): "
             f"**{'passes' if d2 else 'fails'}** ("
             + "; ".join(f"L{L}: ×{np.exp(m):.2f} [{np.exp(lo):.2f}, {np.exp(hi):.2f}]" for L, m, lo, hi in late) + ").", "",
             "| layer | alpha | flip | value TV | top move changes | KL (policy) | Spearman ρ | random: flip | random: top move changes | random: KL |",
             "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for L in LAYERS:
        s, r = per[L]["steer"], per[L]["random"]
        lines.append(f"| {L} | {alphas[L]} | {s['flip'].mean():.0%} | {s['tv'].mean():.2f} | {s['top_change'].mean():.0%} | "
                     f"{s['kl'].mean():.3f} | {np.nanmean(s['rho']):.2f} | {r['flip'].mean():.0%} | "
                     f"{r['top_change'].mean():.0%} | {r['kl'].mean():.3f} |")
    REPORT.write_text(REPORT.read_text() + "\n".join(lines) + "\n")
    fu["done"] = True
    state["followup"] = fu
    RESULTS.write_text(json.dumps(state))
    print("appended follow-up")


if __name__ == "__main__":
    main()
