"""Step 2, part 1: what do Leela's MLP neurons respond to in KPvK?

1. Sample quiet KPvK positions and label them with the tablebase.
2. Run them through the network (net.py) and, for every neuron in every
   layer, keep its peak activation over the 64 squares and where the peak was.
   (All the activations would be 6,000 x 15 x 64 x 1,024 numbers, ~12 GB, so
   we keep only the peak. The full 8x8 map is recomputed for the examples we
   show.)
3. Pick a handful of neurons per layer and list their top-activating
   positions in reports/neurons_kpvk.md.

How we pick neurons. In KPvK the interesting question is "can the defending
king stop the pawn?", so we rank each layer's neurons by the correlation
between their peak activation and the position being a draw. That's a way to
choose where to look, not evidence that a neuron "means" anything: that
comes from the hand-edited tests in neuron_tests.py.

    uv run --group interp src/neurons_kpvk.py [--n 6000]
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from net import D_MLP, N_LAYERS, LeelaNet, token_square
from sampling import sample_cohort
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "results" / "kpvk_acts.npz"
REPORT = ROOT / "reports" / "neurons_kpvk.md"
PER_LAYER = 3
TOP = 6


def collect(n: int, batch: int = 128) -> dict:
    boards = sample_cohort("KPvK", n, seed=2)
    with Tablebase() as tb:
        wdl = np.array([tb.result(b) for b in boards], dtype=np.int8)  # -1/0/1, side to move
    net = LeelaNet()
    peak = np.zeros((n, N_LAYERS, D_MLP), dtype=np.float16)
    where = np.zeros((n, N_LAYERS, D_MLP), dtype=np.uint8)
    value = np.zeros((n, 3), dtype=np.float32)
    for start in range(0, n, batch):
        chunk = boards[start:start + batch]
        acts, v = net.mlp_activations(chunk)  # (b, layers, 64, 1024)
        peak[start:start + len(chunk)] = acts.max(axis=2)
        where[start:start + len(chunk)] = acts.argmax(axis=2)
        value[start:start + len(chunk)] = v
        print(f"{start + len(chunk)}/{n}", end="\r", flush=True)
    data = dict(fens=np.array([b.fen() for b in boards]), wdl=wdl, peak=peak, where=where,
                value=value)
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, **data)
    return data


def correlations(peak: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pearson correlation of every (layer, neuron) peak with a 0/1 target."""
    x = peak.astype(np.float32)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    t = (target - target.mean()) / target.std()
    return np.einsum("nld,n->ld", x, t) / len(t)


def square_content(board: chess.Board, square: int) -> str:
    """What sits on a square, from the side to move's point of view."""
    piece = board.piece_at(square)
    if piece is None:
        return "empty"
    owner = "our" if piece.color == board.turn else "their"
    return f"{owner} {chess.piece_name(piece.piece_type)}"


def relative_to_pawn(board: chess.Board, square: int) -> str:
    """Offset of a square from the pawn, in the pawn's direction of travel:
    '+1' is the square in front of the pawn, '+1,-1' one ahead and one to
    the left (from the pawn owner's side)."""
    (pawn,) = board.pieces(chess.PAWN, chess.WHITE)  # KPvK: White has the pawn
    dr = chess.square_rank(square) - chess.square_rank(pawn)
    df = chess.square_file(square) - chess.square_file(pawn)
    return f"{dr:+d}" + (f",{df:+d}" if df else "")


def lichess(fen: str) -> str:
    return "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")


RESULT = {1: "win", 0: "draw", -1: "loss"}


def describe(data: dict, layer: int, neuron: int, corr: float) -> list[str]:
    peak = data["peak"][:, layer, neuron].astype(np.float32)
    order = np.argsort(-peak)
    top50 = order[:50]
    contents, offsets = Counter(), Counter()
    for i in top50:
        board = chess.Board(str(data["fens"][i]))
        sq = token_square(int(data["where"][i, layer, neuron]), board.turn == chess.WHITE)
        contents[square_content(board, sq)] += 1
        offsets[relative_to_pawn(board, sq)] += 1
    draws_top = sum(data["wdl"][i] == 0 for i in top50)
    lines = [
        f"### L{layer}N{neuron}",
        "",
        f"Correlation with draw: **{corr:+.2f}**. Peak activation: median {np.median(peak):.2f}, "
        f"max {peak.max():.2f}. Draws among the top 50: {draws_top}/50 "
        f"(base rate {np.mean(data['wdl'] == 0):.0%}).",
        "",
        "Where it peaks in its top 50 positions: "
        + ", ".join(f"{k} {v}" for k, v in contents.most_common(4))
        + "; offset from the pawn (ranks ahead, files across): "
        + ", ".join(f"{k} {v}" for k, v in offsets.most_common(4)) + ".",
        "",
        "| # | position | to move | truth (side to move) | peak | at |",
        "|--:|---|---|---|--:|---|",
    ]
    for rank, i in enumerate(order[:TOP], 1):
        fen = str(data["fens"][i])
        board = chess.Board(fen)
        sq = token_square(int(data["where"][i, layer, neuron]), board.turn == chess.WHITE)
        lines.append(f"| {rank} | [`{fen.split()[0]}`]({lichess(fen)}) "
                     f"| {'White' if board.turn else 'Black'} | {RESULT[int(data['wdl'][i])]} "
                     f"| {peak[i]:.2f} | {chess.square_name(sq)} ({square_content(board, sq)}) |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=6000)
    args = parser.parse_args()
    data = dict(np.load(CACHE)) if CACHE.exists() else collect(args.n)
    is_draw = (data["wdl"] == 0).astype(np.float32)
    corr = correlations(data["peak"], is_draw)

    lines = [
        "# KPvK: neurons whose activity tracks \"draw\"",
        "",
        f"{len(data['fens'])} quiet random KPvK positions (White has the pawn; either side to move), "
        f"{np.mean(is_draw):.0%} drawn. For each layer, the {PER_LAYER} MLP neurons whose peak "
        "activation (max over the 64 squares) correlates most strongly with the position being a "
        "draw, and their top-activating positions. Squares are named from White's side; "
        "\"our\"/\"their\" are from the side to move's.",
        "",
        "Generated by `uv run --group interp src/neurons_kpvk.py`.",
        "",
        "## Summary",
        "",
        "| layer | strongest |corr| with draw | neurons picked |",
        "|--:|--:|---|",
    ]
    picked = []
    for layer in range(N_LAYERS):
        best = np.argsort(-np.abs(corr[layer]))[:PER_LAYER]
        picked += [(layer, int(n)) for n in best]
        lines.append(f"| {layer} | {abs(corr[layer, best[0]]):.2f} | "
                     + ", ".join(f"N{n} ({corr[layer, n]:+.2f})" for n in best) + " |")
    lines += ["", "## Neurons", ""]
    for layer, neuron in picked:
        lines += describe(data, layer, neuron, float(corr[layer, neuron])) + [""]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines))
    print(f"\nWrote {REPORT}")


if __name__ == "__main__":
    main()
