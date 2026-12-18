"""Experiment 5: a small sparse autoencoder on layer 6's residual stream.

THE PLAN, committed before the autoencoder was trained.

Data: step 1's positions (all 143 signatures), shuffled as in PR #10
(describe_neurons.position_pool). Layer 6 output (after its second layer
norm), every token. Train on positions [0, 12000) (768,000 tokens). Name
features on [12000, 13500), test the names on [13500, 15000).

Autoencoder: 768 -> 4,096 latents (ReLU) -> 768, decoder columns unit norm,
loss = mean squared error + lambda x L1 of the latents. Inputs scaled by one
constant so their mean squared norm is 768. Adam, lr 1e-3, batch 4,096,
3 epochs. lambda: one epoch each for lambda in {1, 3, 10, 30} x 1e-4 on
the training tokens; keep the smallest lambda whose mean number of active
latents per token (L0) is <= 40. Reported: fraction of variance explained on
held-out tokens, dead latents.

Naming. 30 latents drawn at random (seed 0) from those active on 0.05% to 20%
of naming tokens. "Fires" = latent > 0. Each is named automatically by the
best rule on the naming tokens, from a fixed library of token facts:
  - square facts: holds our / their king, queen, rook, bishop, knight, pawn;
    empty; attacked by us; attacked by them; next to our king; next to their
    king (14);
  - position facts: we win / draw / lose (tablebase); White to move (4);
  rules: one fact, or two facts joined by AND; best = highest F1.
Then scored on the test tokens: recall and precision, as in PR #10. "Clean":
recall >= 80% and precision >= 50%.

Steering. Take the cleanest latent whose rule mentions the tablebase result
(if none, the cleanest latent). Add alpha x its decoder direction (in the
residual stream's own scale) to every token at layer 6, alpha the smallest of
{2, 4, 8, 16} x the latent's median active value that moves the head on the
naming positions. Measure on test positions:
  - if the rule names a result r: share of positions not already called r
    whose verdict becomes r; random direction (same norm) as control;
  - else: mean total variation of the win/draw/loss vs the random control.

Pass bars:
  P1: at least 10 of the 30 sampled latents are clean.
  P2: the steering latent moves the verdict to its result on >= 50% of
      positions not already there, and random <= 10% (or, for a non-result
      latent, total variation >= 2x random).
Prior: P1 40%, P2 40%.

    uv run --group interp src/sae.py   # writes reports/sae.md
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import chess
import numpy as np
import torch

from describe_neurons import position_pool
from net import LeelaNet, _named_output, token_square
from steering import CLASSES
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "sae"
ACTS = OUT / "acts.npy"
META = OUT / "meta.json"
MODEL = OUT / "sae.pt"
STATE = OUT / "state.json"
REPORT = ROOT / "reports" / "sae.md"
LAYER = 6
TRAIN, NAME, TEST = (0, 12000), (12000, 13500), (13500, 15000)
D, H = 768, 4096
LAMBDAS = [1e-4, 3e-4, 1e-3, 3e-3]
L0_MAX = 40
N_SAMPLE = 30


class SAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = torch.nn.Linear(D, H)
        self.dec = torch.nn.Linear(H, D, bias=False)
        self.b = torch.nn.Parameter(torch.zeros(D))
        with torch.no_grad():
            self.dec.weight /= self.dec.weight.norm(dim=0, keepdim=True)
            self.enc.weight.copy_(self.dec.weight.T)
            self.enc.bias.zero_()

    def encode(self, x):
        return torch.relu(self.enc(x - self.b))

    def forward(self, x):
        z = self.encode(x)
        return self.dec(z) + self.b, z


@torch.no_grad()
def collect(net: LeelaNet) -> tuple[np.ndarray, list[str]]:
    fens = position_pool()[:TEST[1]]
    if ACTS.exists():
        return np.load(ACTS, mmap_mode="r"), fens
    OUT.mkdir(parents=True, exist_ok=True)
    acts = np.lib.format.open_memmap(ACTS, mode="w+", dtype=np.float16, shape=(len(fens) * 64, D))
    for start in range(0, len(fens), 64):
        boards = [chess.Board(f) for f in fens[start:start + 64]]
        with net._capture([f"encoder{LAYER}/ln2"]) as store:
            net.model(net.inputs(boards))
        acts[start * 64:(start + len(boards)) * 64] = store[f"encoder{LAYER}/ln2"].float().numpy()
        print(f"acts {start + len(boards)}/{len(fens)}", end="\r", flush=True)
    acts.flush()
    return np.load(ACTS, mmap_mode="r"), fens


def train(acts, scale, lam, epochs, seed=0) -> tuple[SAE, float]:
    torch.manual_seed(seed)
    sae = SAE()
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    n = TRAIN[1] * 64
    rng = np.random.default_rng(seed)
    l0s = []
    for ep in range(epochs):
        order = rng.permutation(n)
        for k, start in enumerate(range(0, n, 4096)):
            idx = np.sort(order[start:start + 4096])
            x = torch.from_numpy(np.asarray(acts[idx], dtype=np.float32) / scale)
            xh, z = sae(x)
            loss = ((xh - x) ** 2).sum(1).mean() / D + lam * z.abs().sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.dec.weight /= sae.dec.weight.norm(dim=0, keepdim=True)
            if ep == epochs - 1 and k >= (n // 4096) // 2:
                l0s.append(float((z > 0).float().sum(1).mean()))
            if k % 50 == 0:
                print(f"lam {lam} ep {ep} step {k} loss {loss.item():.4f} L0 {(z > 0).float().sum(1).mean():.1f}",
                      flush=True)
    return sae, float(np.mean(l0s))


def token_facts(b: chess.Board, result: int) -> np.ndarray:
    """(64 tokens, 18 facts) booleans, tokens in the network's order."""
    me, op = b.turn, not b.turn
    F = np.zeros((64, 18), dtype=bool)
    order = [chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN]
    for tok in range(64):
        sq = token_square(tok, b.turn == chess.WHITE)
        p = b.piece_at(sq)
        if p is not None:
            F[tok, order.index(p.piece_type) + (0 if p.color == me else 6)] = True
        F[tok, 12] = p is None
        F[tok, 13] = b.is_attacked_by(me, sq)
        F[tok, 14] = b.is_attacked_by(op, sq)
        F[tok, 15] = chess.square_distance(sq, b.king(me)) == 1
        F[tok, 16] = chess.square_distance(sq, b.king(op)) == 1
    F[:, 17] = False
    pos = np.array([result == 1, result == 0, result == -1, b.turn == chess.WHITE])
    return np.concatenate([F[:, :17], np.repeat(pos[None], 64, 0)], 1)


FACT_NAMES = ([f"holds our {p}" for p in ("king", "queen", "rook", "bishop", "knight", "pawn")]
              + [f"holds their {p}" for p in ("king", "queen", "rook", "bishop", "knight", "pawn")]
              + ["empty", "attacked by us", "attacked by them", "next to our king", "next to their king",
                 "we win", "we draw", "we lose", "White to move"])
RESULT_FACTS = {"we win": 1, "we draw": 0, "we lose": -1}


def best_rule(fires: np.ndarray, F: np.ndarray):
    rules = [(i,) for i in range(F.shape[1])] + list(combinations(range(F.shape[1]), 2))
    best, best_f1 = None, -1.0
    tp_base = fires.sum()
    for r in rules:
        h = F[:, r].all(1)
        tp = (h & fires).sum()
        if tp == 0:
            continue
        prec, rec = tp / h.sum(), tp / tp_base
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best, best_f1 = r, f1
    return best


@torch.no_grad()
def steered_wdl(net, boards, vec):
    module = dict(net.model.named_modules())[f"encoder{LAYER}/ln2"]
    h = None
    if vec is not None:
        add = torch.from_numpy(vec.astype(np.float32))
        h = module.register_forward_hook(lambda _m, _i, out: out + add.to(out.dtype))
    try:
        out = []
        for s in range(0, len(boards), 128):
            out.append(_named_output(net.model(net.inputs(boards[s:s + 128])), "wdl").float().numpy())
    finally:
        if h is not None:
            h.remove()
    return np.concatenate(out)


def main() -> None:
    net = LeelaNet()
    acts, fens = collect(net)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    sample = np.asarray(acts[np.random.default_rng(1).choice(TRAIN[1] * 64, 50000, replace=False)], dtype=np.float32)
    scale = float(np.sqrt((sample ** 2).sum(1).mean() / D))
    if "lambda" not in state:
        sweep = {}
        for lam in LAMBDAS:
            _, l0 = train(acts, scale, lam, 1)
            sweep[str(lam)] = l0
            print(f"sweep lam {lam}: L0 {l0:.1f}", flush=True)
        ok = [lam for lam in LAMBDAS if sweep[str(lam)] <= L0_MAX]
        state["sweep"], state["lambda"] = sweep, (min(ok) if ok else max(LAMBDAS))
        STATE.write_text(json.dumps(state))
    if MODEL.exists():
        sae = SAE()
        sae.load_state_dict(torch.load(MODEL))
    else:
        sae, l0 = train(acts, scale, state["lambda"], 3)
        torch.save(sae.state_dict(), MODEL)
        state["l0_train"] = l0
        STATE.write_text(json.dumps(state))
    sae.eval()

    with Tablebase() as tb:
        results = np.array([int(tb.result(chess.Board(f))) if abs(tb.wdl(chess.Board(f))) != 1 else 0
                            for f in fens[NAME[0]:TEST[1]]])
    boards = [chess.Board(f) for f in fens[NAME[0]:TEST[1]]]
    F = np.concatenate([token_facts(b, r) for b, r in zip(boards, results)])
    lo, hi = NAME[0] * 64, TEST[1] * 64
    n_name = (NAME[1] - NAME[0]) * 64
    counts_name = np.zeros(H)
    counts_all = np.zeros(H)
    sse = sst = 0.0
    xs = np.zeros(D)
    for s0 in range(lo, hi, 8192):
        x = torch.from_numpy(np.asarray(acts[s0:min(s0 + 8192, hi)], dtype=np.float32) / scale)
        with torch.no_grad():
            xh, z = sae(x)
        zp = (z > 0).numpy()
        counts_all += zp.sum(0)
        k_name = max(0, min(lo + n_name, s0 + len(x)) - s0)
        counts_name += zp[:k_name].sum(0)
        sse += float(((xh - x) ** 2).sum())
        xs += x.numpy().sum(0)
    mean = xs / (hi - lo)
    for s0 in range(lo, hi, 8192):
        x = np.asarray(acts[s0:min(s0 + 8192, hi)], dtype=np.float32) / scale
        sst += float(((x - mean) ** 2).sum())
    fvu = sse / sst
    freq = counts_name / n_name
    dead = float((counts_all == 0).mean())
    alive = np.flatnonzero((freq >= 0.0005) & (freq <= 0.2))
    pick = np.random.default_rng(0).choice(alive, min(N_SAMPLE, len(alive)), replace=False)
    Zp = []
    for s0 in range(lo, hi, 8192):
        x = torch.from_numpy(np.asarray(acts[s0:min(s0 + 8192, hi)], dtype=np.float32) / scale)
        with torch.no_grad():
            Zp.append(sae.encode(x).numpy()[:, pick])
    Zp = np.concatenate(Zp)
    Zn, Zt, Fn, Ft = Zp[:n_name], Zp[n_name:], F[:n_name], F[n_name:]
    named = []
    for col, j in enumerate(pick):
        rule = best_rule(Zn[:, col] > 0, Fn)
        h = Ft[:, rule].all(1)
        fires = Zt[:, col] > 0
        rec = float((h & fires).sum() / max(fires.sum(), 1))
        prec = float((h & fires).sum() / max(h.sum(), 1))
        named.append({"col": col, "latent": int(j), "freq": float(freq[j]), "rule": " AND ".join(FACT_NAMES[i] for i in rule),
                      "facts": [FACT_NAMES[i] for i in rule], "recall": rec, "precision": prec,
                      "clean": rec >= 0.8 and prec >= 0.5})
    clean = [n for n in named if n["clean"]]
    res_clean = [n for n in clean if any(f in RESULT_FACTS for f in n["facts"])]
    pool = res_clean or clean or named
    steer = max(pool, key=lambda n: (n["precision"] + n["recall"]))
    j, col = steer["latent"], steer["col"]
    direction = sae.dec.weight[:, j].detach().numpy() * scale
    med = float(np.median(Zn[Zn[:, col] > 0, col])) if (Zn[:, col] > 0).any() else 1.0
    target = next((RESULT_FACTS[f] for f in steer["facts"] if f in RESULT_FACTS), None)
    name_boards = boards[:NAME[1] - NAME[0]]
    test_boards = boards[NAME[1] - NAME[0]:]
    base_name = steered_wdl(net, name_boards, None)
    alpha = None
    for a in (2, 4, 8, 16):
        w = steered_wdl(net, name_boards, a * med * direction)
        if (w.argmax(1) != base_name.argmax(1)).mean() >= 0.05:
            alpha = a
            break
    alpha = alpha or 16
    vec = alpha * med * direction
    rvec = np.random.default_rng(2).standard_normal(D).astype(np.float32)
    rvec *= np.linalg.norm(vec) / np.linalg.norm(rvec)
    base = steered_wdl(net, test_boards, None)
    st = steered_wdl(net, test_boards, vec)
    rd = steered_wdl(net, test_boards, rvec)
    out = {"fvu": fvu, "dead": dead, "named": named, "steer": steer, "alpha": alpha, "median": med,
           "target": target, "vec_norm": float(np.linalg.norm(vec))}
    if target is not None:
        cls = [int(c) for c in CLASSES]
        v0 = np.array([cls[i] for i in base.argmax(1)])
        m = v0 != target
        out["moved"] = float((np.array([cls[i] for i in st.argmax(1)])[m] == target).mean())
        out["moved_random"] = float((np.array([cls[i] for i in rd.argmax(1)])[m] == target).mean())
        out["n_not_target"] = int(m.sum())
    out["tvd"] = float(0.5 * np.abs(st - base).sum(1).mean())
    out["tvd_random"] = float(0.5 * np.abs(rd - base).sum(1).mean())
    state.update(out)
    STATE.write_text(json.dumps(state))
    report(state)


def report(s) -> None:
    named = s["named"]
    n_clean = sum(n["clean"] for n in named)
    p1 = n_clean >= 10
    if s["target"] is not None:
        p2 = s["moved"] >= 0.5 and s["moved_random"] <= 0.1
        steer_line = (f"verdict moved to \"{ {1: 'win', 0: 'draw', -1: 'loss'}[s['target']] }\" on {s['moved']:.0%} of "
                      f"{s['n_not_target']} test positions not already there (random {s['moved_random']:.0%})")
    else:
        p2 = s["tvd"] >= 2 * s["tvd_random"]
        steer_line = f"total variation {s['tvd']:.3f} vs random {s['tvd_random']:.3f}"
    lines = ["# Experiment 5: a sparse autoencoder on layer 6", "",
             "Generated by `uv run --group interp src/sae.py`; plan and pass bars in its docstring, committed "
             "before training.", "",
             "## Headline", "",
             f"- Autoencoder: 4,096 latents, lambda {s['lambda']}, L0 {s.get('l0_train', float('nan')):.1f} active per "
             f"token; unexplained variance on held-out tokens {s['fvu']:.1%}; dead latents {s['dead']:.1%}.",
             f"- **Naming** (P1): {n_clean} of {len(named)} randomly drawn latents have a clean rule (recall ≥ 80%, "
             f"precision ≥ 50% on test tokens). P1 **{'passes' if p1 else 'fails'}**.",
             f"- **Steering** (P2) with latent {s['steer']['latent']} (\"{s['steer']['rule']}\", recall "
             f"{s['steer']['recall']:.0%}, precision {s['steer']['precision']:.0%}), alpha {s['alpha']} × median "
             f"{s['median']:.2f}: {steer_line}. P2 **{'passes' if p2 else 'fails'}**.", "",
             "## The 30 sampled latents", "",
             "| latent | fires on | best rule (from naming tokens) | recall | precision | clean |",
             "|--:|--:|---|--:|--:|---|"]
    for n in sorted(named, key=lambda n: -(n["precision"] + n["recall"])):
        lines.append(f"| {n['latent']} | {n['freq']:.2%} | {n['rule']} | {n['recall']:.0%} | {n['precision']:.0%} | "
                     f"{'**yes**' if n['clean'] else 'no'} |")
    lines += ["", "Lambda sweep (L0 after one epoch): " + ", ".join(f"{k}: {v:.1f}" for k, v in s["sweep"].items()) + "."]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
