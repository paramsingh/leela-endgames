"""Step 2, part 4: a random neuron audit. Are Leela's neurons clean?

L4N859 looked clean: it fires on a square the pawn attacks, and how strongly
it fires tracks the rule-of-the-square race, which the tablebase confirms.
But we found it by ranking 15,360 neurons by correlation with "draw" and
taking the top one. That's the best case. This script asks what a *typical*
neuron looks like.

1. Sample 50 neurons at random, spread evenly over the 15 layers (seed 0).
2. Check each one is alive. Peak activations in KPvK come from the cache
   that neurons_kpvk.py made (6,000 positions). For comparison we also run a
   reference set: 1,500 positions from step 1's other endgames and 1,000
   positions reached by random play from the starting position. A neuron that's
   silent in KPvK but active there can't be judged with KPvK.
3. For each neuron that is active in KPvK, profile it: where on the board it
   peaks, and how its peak follows simple chess features (the result, whose
   move it is, the race margin, king distances, pawn rank, ...). Write that to
   results/neuron_audit_profiles.md, which is what we read to write a job.
4. The jobs are hand-written in JOBS below, each with a test the script runs:
   fit the job's threshold on half of the positions, then score it on the
   other half. Writes reports/neuron_audit_kpvk.md.

    uv run --group interp src/neuron_audit.py
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import chess
import numpy as np

from net import D_MLP, N_LAYERS, LeelaNet, token_square

ROOT = Path(__file__).resolve().parent.parent
KPVK = ROOT / "results" / "kpvk_acts.npz"
REF = ROOT / "results" / "neuron_audit_ref.npz"
PROFILES = ROOT / "results" / "neuron_audit_profiles.md"
REPORT = ROOT / "reports" / "neuron_audit_kpvk.md"
POSITIONS = ROOT / "results" / "positions"

N_NEURONS = 50
SEED = 0
ALIVE = 0.5  # a neuron "fires" in a position if its peak over the squares is above this


def pick_neurons(n: int = N_NEURONS, seed: int = SEED) -> list[tuple[int, int]]:
    """n neurons, as evenly over the layers as n allows (50 = 3 per layer + 5)."""
    rng = np.random.default_rng(seed)
    layers = [layer for _ in range(n // N_LAYERS) for layer in range(N_LAYERS)]
    layers += sorted(rng.choice(N_LAYERS, n - len(layers), replace=False).tolist())
    picked: set[tuple[int, int]] = set()
    out = []
    for layer in layers:
        while True:
            neuron = int(rng.integers(D_MLP))
            if (layer, neuron) not in picked:
                picked.add((layer, neuron))
                out.append((layer, neuron))
                break
    return sorted(out)


# --- the reference set ---------------------------------------------------------

def random_game_positions(n: int, seed: int) -> list[chess.Board]:
    """Positions after 6-60 random plies from the start: crude, but they have
    all the pieces, which KPvK doesn't."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(6, 60)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if not b.is_game_over() and not b.has_legal_en_passant():  # encode() can't do e.p.
            out.append(chess.Board(b.fen()))  # drop the move stack: we feed one position
    return out


def endgame_positions(n: int, seed: int) -> list[chess.Board]:
    rows = []
    for path in sorted(POSITIONS.glob("*.jsonl")):
        if path.stem != "KPvK":
            rows += [json.loads(line)["fen"] for line in path.open()]
    rng = random.Random(seed)
    return [chess.Board(f) for f in rng.sample(rows, n)]


def reference_peaks(neurons: list[tuple[int, int]]) -> dict:
    if REF.exists():
        d = dict(np.load(REF))
        if [tuple(x) for x in d["neurons"].tolist()] == neurons:
            return d
    groups = {"endgames": endgame_positions(1500, SEED), "games": random_game_positions(1000, SEED)}
    layers = sorted({layer for layer, _ in neurons})
    net = LeelaNet()
    out = {"neurons": np.array(neurons)}
    for name, boards in groups.items():
        peaks = np.zeros((len(boards), len(neurons)), dtype=np.float32)
        for start in range(0, len(boards), 64):
            chunk = boards[start:start + 64]
            acts, _ = net.mlp_activations(chunk, layers)  # (b, len(layers), 64, 1024)
            for j, (layer, neuron) in enumerate(neurons):
                peaks[start:start + len(chunk), j] = acts[:, layers.index(layer), :, neuron].max(axis=1)
            print(f"{name} {start + len(chunk)}/{len(boards)}", end="\r", flush=True)
        out[name] = peaks
    np.savez_compressed(REF, **out)
    return out


# --- KPvK features ---------------------------------------------------------------

@dataclass
class Pos:
    board: chess.Board
    wdl: int  # tablebase, side to move

    @property
    def pawn(self) -> int:
        (p,) = self.board.pieces(chess.PAWN, chess.WHITE)  # KPvK: White has the pawn
        return p


def features(p: Pos) -> dict[str, float]:
    b, pawn = p.board, p.pawn
    wk, bk = b.king(chess.WHITE), b.king(chess.BLACK)
    rank, file = chess.square_rank(pawn), chess.square_file(pawn)
    queening = chess.square(file, 7)
    pawn_moves = 7 - rank - (1 if rank == 1 else 0)
    margin = pawn_moves - chess.square_distance(bk, queening) + (0 if b.turn == chess.BLACK else 1)
    front = [chess.square(file, r) for r in range(rank + 1, 8)]
    return {
        "draw (tablebase)": float(p.wdl == 0),
        "Black (defender) to move": float(b.turn == chess.BLACK),
        "race margin (king catches pawn if >= 0)": float(margin),
        "pawn rank": float(rank + 1),
        "rook pawn": float(file in (0, 7)),
        "pawn file: distance from edge": float(min(file, 7 - file)),
        "black king: distance to pawn": float(chess.square_distance(bk, pawn)),
        "black king: distance to queening square": float(chess.square_distance(bk, queening)),
        "white king: distance to pawn": float(chess.square_distance(wk, pawn)),
        "white king: distance to queening square": float(chess.square_distance(wk, queening)),
        "kings: distance apart": float(chess.square_distance(wk, bk)),
        "black king in front of the pawn": float(bk in front),
        "white king ahead of the pawn": float(chess.square_rank(wk) > rank),
        "black king: rank": float(chess.square_rank(bk) + 1),
        "white king: rank": float(chess.square_rank(wk) + 1),
        "black king: distance from edge": float(min(chess.square_file(bk), 7 - chess.square_file(bk),
                                                    chess.square_rank(bk), 7 - chess.square_rank(bk))),
        "white king: distance from edge": float(min(chess.square_file(wk), 7 - chess.square_file(wk),
                                                    chess.square_rank(wk), 7 - chess.square_rank(wk))),
        "in check": float(b.is_check()),
        "legal moves for side to move": float(b.legal_moves.count()),
    }


def peak_site(p: Pos, token: int) -> dict[str, str]:
    """Describe the square a neuron peaked on, several ways."""
    b = p.board
    sq = token_square(token, b.turn == chess.WHITE)
    piece = b.piece_at(sq)
    if piece is None:
        content = "empty"
    else:
        content = ("our " if piece.color == b.turn else "their ") + chess.piece_name(piece.piece_type)

    def offset(frm: int, flip: bool) -> str:
        dr = chess.square_rank(sq) - chess.square_rank(frm)
        df = chess.square_file(sq) - chess.square_file(frm)
        if flip:  # from Black's side, so "+1" is towards Black's back rank... i.e. away from Black
            dr, df = -dr, -df
        return f"{dr:+d},{df:+d}"

    stm_view = sq if b.turn == chess.WHITE else chess.square_mirror(sq)
    return {
        "content": content,
        "from pawn": offset(p.pawn, False),
        "from white king": offset(b.king(chess.WHITE), False),
        "from black king": offset(b.king(chess.BLACK), True),
        "square (side to move's view)": chess.square_name(stm_view),
    }


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.std() < 1e-6 or y.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability a random positive outscores a random negative (ties count half)."""
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def lichess(fen: str) -> str:
    return "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")


RESULT = {1: "win", 0: "draw", -1: "loss"}


# --- profiles: what we read to write a job ------------------------------------------

def load_kpvk() -> tuple[dict, list[Pos], dict[str, np.ndarray]]:
    d = dict(np.load(KPVK))
    pos = [Pos(chess.Board(str(f)), int(w)) for f, w in zip(d["fens"], d["wdl"])]
    feats = [features(p) for p in pos]
    table = {k: np.array([f[k] for f in feats]) for k in feats[0]}
    return d, pos, table


def activity(peaks: np.ndarray) -> float:
    return float(np.mean(peaks > ALIVE))


def profile(layer: int, neuron: int, d: dict, pos: list[Pos], table: dict, ref: dict, j: int) -> list[str]:
    act = d["peak"][:, layer, neuron].astype(np.float32)
    lines = [f"## L{layer}N{neuron}", "",
             f"KPvK: fires in {activity(act):.0%} (99th pct {np.percentile(act, 99):.2f}, max {act.max():.2f}); "
             f"endgames {activity(ref['endgames'][:, j]):.0%} (99th {np.percentile(ref['endgames'][:, j], 99):.2f}); "
             f"random games {activity(ref['games'][:, j]):.0%} (99th {np.percentile(ref['games'][:, j], 99):.2f})", ""]
    if act.max() < ALIVE:
        return lines
    cs = sorted(((corr(act, v), k) for k, v in table.items()), key=lambda t: -abs(t[0]))
    lines.append("Correlations: " + "; ".join(f"{k} {c:+.2f}" for c, k in cs[:6]))
    for color in (chess.WHITE, chess.BLACK):
        sel = np.array([p.board.turn == color for p in pos])
        cs2 = sorted(((corr(act[sel], v[sel]), k) for k, v in table.items()), key=lambda t: -abs(t[0]))
        lines.append(f"  {'White' if color else 'Black'} to move (fires {activity(act[sel]):.0%}): "
                     + "; ".join(f"{k} {c:+.2f}" for c, k in cs2[:5]))
    top = np.argsort(-act)[:max(30, int(0.05 * len(act)))]
    sites = [peak_site(pos[i], int(d["where"][i, layer, neuron])) for i in top]
    for key in sites[0]:
        common = Counter(s[key] for s in sites).most_common(3)
        lines.append(f"Top {len(top)} peak, {key}: " + ", ".join(f"{k} {v}" for k, v in common))
    lines.append("")
    for i in np.argsort(-act)[:6]:
        s = peak_site(pos[i], int(d["where"][i, layer, neuron]))
        lines.append(f"  {act[i]:5.2f} {pos[i].board.fen().split(' 0')[0]:28s} {RESULT[pos[i].wdl]:4s} "
                     f"at {chess.square_name(token_square(int(d['where'][i, layer, neuron]), pos[i].board.turn))} "
                     f"({s['content']}; pawn {s['from pawn']})")
    lines.append("")
    return lines


def write_profiles() -> None:
    neurons = pick_neurons()
    ref = reference_peaks(neurons)
    d, pos, table = load_kpvk()
    lines = ["# Profiles of 50 random neurons (scratch, for reading)", ""]
    for j, (layer, neuron) in enumerate(neurons):
        lines += profile(layer, neuron, d, pos, table, ref, j)
    PROFILES.write_text("\n".join(lines))
    print(f"\nWrote {PROFILES}")
