"""Experiment 5b: do the latents name *where*, not just *what*?

Experiment 5 found 0 of 30 sampled latents clean under a library of 21 token
facts (piece on the token, empty, attacked, next to a king, the result,
side to move). Most latents fire on 0.1-1% of tokens: far rarer than any
fact in that library except the rarer pieces. A per-token code in a chess
network plausibly says "this piece on THIS square", and the library has no
square facts at all.

THE PLAN, committed before this script was run.

Same autoencoder, same 30 latents, same naming and test tokens, same rule
search (one fact, or two joined by AND; best F1 on naming tokens; recall and
precision on test tokens; clean = recall >= 80% and precision >= 50%).
Library = experiment 5's 21 facts + 80 square facts in the network's own
frame (squares as seen by the side to move): token is square s (64), token
on file f (8), token on rank r (8).

Bar P1b: >= 10 of the 30 latents are clean with the extended library.
Reported: how many best rules use a square fact; mean F1 gain over the
21-fact library.

Prior: 45%.

    uv run --group interp src/sae_squares.py   # appends to reports/sae.md
"""

from __future__ import annotations

import json

import chess
import numpy as np
import torch

from describe_neurons import position_pool
from sae import ACTS, FACT_NAMES, MODEL, NAME, REPORT, SAE, STATE, TEST, TRAIN, D, token_facts
from tablebase import Tablebase

SQ_NAMES = ([f"token is {chess.square_name(t)}" for t in range(64)] + [f"token on file {'abcdefgh'[f]}" for f in range(8)]
            + [f"token on rank {r + 1}" for r in range(8)])
NAMES = FACT_NAMES + SQ_NAMES


def square_facts(n_pos: int) -> np.ndarray:
    t = np.arange(64)
    S = np.concatenate([np.eye(64, dtype=bool), (t[:, None] % 8) == np.arange(8), (t[:, None] // 8) == np.arange(8)], 1)
    return np.tile(S, (n_pos, 1))


def best_rule(fires: np.ndarray, F: np.ndarray):
    tp_base = fires.sum()
    best, best_f1 = None, -1.0
    Ff = F[fires]
    hs = F.sum(0)
    for i in range(F.shape[1]):
        # pairs (i, j) for j >= i; j == i is the single fact i
        tp = (Ff[:, i:i + 1] & Ff[:, i:]).sum(0)
        h = (F[:, i:i + 1] & F[:, i:]).sum(0) if hs[i] else np.zeros(F.shape[1] - i)
        with np.errstate(divide="ignore", invalid="ignore"):
            f1 = np.where(tp > 0, 2 * tp / (h + tp_base), -1.0)
        k = int(np.argmax(f1))
        if f1[k] > best_f1:
            best_f1, best = float(f1[k]), (i,) if k == 0 else (i, i + k)
    return best, best_f1


def main() -> None:
    state = json.loads(STATE.read_text())
    fens = position_pool()[:TEST[1]]
    acts = np.load(ACTS, mmap_mode="r")
    sample = np.asarray(acts[np.random.default_rng(1).choice(TRAIN[1] * 64, 50000, replace=False)], dtype=np.float32)
    scale = float(np.sqrt((sample ** 2).sum(1).mean() / D))
    sae = SAE()
    sae.load_state_dict(torch.load(MODEL))
    sae.eval()
    boards = [chess.Board(f) for f in fens[NAME[0]:TEST[1]]]
    with Tablebase() as tb:
        results = [int(tb.result(b)) if abs(tb.wdl(b)) != 1 else 0 for b in boards]
    F = np.concatenate([np.concatenate([token_facts(b, r) for b, r in zip(boards, results)]),
                        square_facts(len(boards))], 1)
    lats = [n["latent"] for n in state["named"]]
    lo, hi = NAME[0] * 64, TEST[1] * 64
    Z = []
    for s0 in range(lo, hi, 8192):
        x = torch.from_numpy(np.asarray(acts[s0:min(s0 + 8192, hi)], dtype=np.float32) / scale)
        with torch.no_grad():
            Z.append(sae.encode(x).numpy()[:, lats])
    Z = np.concatenate(Z)
    n_name = (NAME[1] - NAME[0]) * 64
    out = []
    for col, n in enumerate(state["named"]):
        rule, f1 = best_rule(Z[:n_name, col] > 0, F[:n_name])
        _, f1_old = best_rule(Z[:n_name, col] > 0, F[:n_name, :len(FACT_NAMES)])
        h = F[n_name:][:, list(rule)].all(1)
        fires = Z[n_name:, col] > 0
        rec = float((h & fires).sum() / max(fires.sum(), 1))
        prec = float((h & fires).sum() / max(h.sum(), 1))
        out.append({"latent": n["latent"], "freq": n["freq"], "rule": " AND ".join(NAMES[i] for i in rule),
                    "square": any(i >= len(FACT_NAMES) for i in rule), "recall": rec, "precision": prec,
                    "clean": rec >= 0.8 and prec >= 0.5, "f1": f1, "f1_old": f1_old})
        print(out[-1]["latent"], out[-1]["rule"], f"{rec:.2f} {prec:.2f}", flush=True)
    state["squares"] = out
    STATE.write_text(json.dumps(state))
    n_clean = sum(o["clean"] for o in out)
    lines = ["", "## Follow-up (5b): adding square identity to the library", "",
             "Pre-registered in `src/sae_squares.py` before it ran. Same latents and tokens; library extended with 80 "
             "square facts in the network's frame (token is s, token on file f, token on rank r).", "",
             f"- Clean latents: **{n_clean} of {len(out)}**. P1b **{'passes' if n_clean >= 10 else 'fails'}**.",
             f"- Best rules that use a square fact: {sum(o['square'] for o in out)} of {len(out)}. Mean F1 on naming "
             f"tokens {np.mean([o['f1'] for o in out]):.2f} vs {np.mean([o['f1_old'] for o in out]):.2f} with the "
             "21-fact library.", "",
             "| latent | fires on | best rule | recall | precision | clean |", "|--:|--:|---|--:|--:|---|"]
    for o in sorted(out, key=lambda o: -(o["precision"] + o["recall"])):
        lines.append(f"| {o['latent']} | {o['freq']:.2%} | {o['rule']} | {o['recall']:.0%} | {o['precision']:.0%} | "
                     f"{'**yes**' if o['clean'] else 'no'} |")
    with REPORT.open("a") as f:
        f.write("\n".join(lines) + "\n")
    print("appended")


if __name__ == "__main__":
    main()
