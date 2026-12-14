"""Step 2, part 5a: write a free description for each of the 50 random neurons.

PR #9 judged each neuron against 12 fixed facts and every KPvK position. That
is harsher than Goodfire's recipe ("Neural Networks Are Already Clean"): judge
a neuron by its *strong* firing, describe it freely, then check that the
description predicts when it fires. This file is the describing half. It
only ever looks at the *discovery* positions. The test half
(test_descriptions.py) uses held-out positions and edited positions, and it
was written and run after the descriptions below were committed.

Positions: step 1's quiet 3-5 piece positions (all 143 signatures), shuffled
with a fixed seed. The first 3,000 are for discovery, the next 3,000 are held
out for the test.

Strong firing: a neuron fires strongly in a position if its peak over the 64
squares is at least half its 99.9th-percentile peak over the discovery
positions (and at least 0.5). A neuron with fewer than 20 strong positions in
discovery gets no description: there's too little to describe.

    uv run --group interp src/describe_neurons.py   # writes reports/neuron_evidence.md
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from net import LeelaNet, token_square
from neuron_audit import pick_neurons
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
POSITIONS = ROOT / "results" / "positions"
DISCOVERY = ROOT / "results" / "describe_discovery.npz"
EVIDENCE = ROOT / "reports" / "neuron_evidence.md"

SEED = 3
N_DISCOVERY = 3000
N_HELDOUT = 3000
MIN_STRONG = 20
TOP = 14


def position_pool() -> list[str]:
    """All step 1 positions, shuffled with a fixed seed. [0, 3000) is
    discovery; [3000, 6000) is held out."""
    fens = []
    for path in sorted(POSITIONS.glob("*.jsonl")):
        fens += [json.loads(line)["fen"] for line in path.open()]
    random.Random(SEED).shuffle(fens)
    return fens


def discovery_fens() -> list[str]:
    return position_pool()[:N_DISCOVERY]


def heldout_fens() -> list[str]:
    return position_pool()[N_DISCOVERY:N_DISCOVERY + N_HELDOUT]


def run(fens: list[str], neurons: list[tuple[int, int]], net: LeelaNet | None = None,
        label: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Peak over the squares, and the token where it is, for each neuron."""
    net = net or LeelaNet()
    layers = sorted({layer for layer, _ in neurons})
    peak = np.zeros((len(fens), len(neurons)), dtype=np.float32)
    where = np.zeros((len(fens), len(neurons)), dtype=np.uint8)
    for start in range(0, len(fens), 64):
        boards = [chess.Board(f) for f in fens[start:start + 64]]
        acts, _ = net.mlp_activations(boards, layers)
        for j, (layer, neuron) in enumerate(neurons):
            a = acts[:, layers.index(layer), :, neuron]
            peak[start:start + len(boards), j] = a.max(axis=1)
            where[start:start + len(boards), j] = a.argmax(axis=1)
        print(f"{label} {start + len(boards)}/{len(fens)}", end="\r", flush=True)
    return peak, where


def strong_threshold(discovery_peaks: np.ndarray) -> float:
    return max(0.5, 0.5 * float(np.percentile(discovery_peaks, 99.9)))


def material(board: chess.Board) -> str:
    def side(color: chess.Color) -> str:
        order = [chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN]
        return "".join(chess.piece_symbol(p).upper() * len(board.pieces(p, color)) for p in order)
    return f"{side(chess.WHITE)}v{side(chess.BLACK)}"


def our_material(board: chess.Board) -> str:
    """Material from the side to move's point of view: ours v theirs."""
    w, b = material(board).split("v")
    return f"{w} v {b}" if board.turn == chess.WHITE else f"{b} v {w}"


def site(board: chess.Board, token: int) -> tuple[int, str]:
    sq = token_square(token, board.turn == chess.WHITE)
    piece = board.piece_at(sq)
    if piece is None:
        what = "empty"
    else:
        what = ("our " if piece.color == board.turn else "their ") + chess.piece_name(piece.piece_type)
    return sq, what


def evidence(layer: int, neuron: int, fens: list[str], peak: np.ndarray, where: np.ndarray,
             tb: Tablebase) -> list[str]:
    t = strong_threshold(peak)
    strong = np.flatnonzero(peak >= t)
    lines = [f"## L{layer}N{neuron}", "",
             f"Strong = peak >= {t:.2f}: {len(strong)} of {len(fens)} discovery positions "
             f"(max {peak.max():.2f}).", ""]
    if len(strong) < MIN_STRONG:
        lines += ["Too few strong positions to describe.", ""]
        return lines
    boards = [chess.Board(fens[i]) for i in strong]
    everyone = [chess.Board(f) for f in fens]

    def lift(fn, label: str, k: int = 6) -> None:
        here = Counter(fn(b) for b in boards)
        base = Counter(fn(b) for b in everyone)
        items = [(v, n, n / len(boards), base[v] / len(everyone)) for v, n in here.most_common(k)]
        lines.append(f"- {label}: " + "; ".join(f"{v} {n} ({p:.0%} vs {q:.0%} overall)" for v, n, p, q in items))

    lift(lambda b: "White" if b.turn else "Black", "side to move")
    lift(our_material, "material, ours v theirs", 8)
    lift(lambda b: str(len(b.piece_map())), "pieces on the board")
    lift(lambda b: {1: "win", 0: "draw", -1: "loss"}[int(tb.result(b))], "result for the side to move")
    lift(lambda b: "in check" if b.is_check() else "not in check", "check")
    sites = Counter(site(b, int(where[i]))[1] for b, i in zip(boards, strong))
    lines.append("- where it peaks: " + "; ".join(f"{k} {v}" for k, v in sites.most_common(6)))
    lines += ["", "Top positions (squares as White sees the board):", ""]
    for i in strong[np.argsort(-peak[strong])][:TOP]:
        b = chess.Board(fens[i])
        sq, what = site(b, int(where[i]))
        r = {1: "win", 0: "draw", -1: "loss"}[int(tb.result(b))]
        lines.append(f"    {peak[i]:5.2f}  {fens[i]:40s} {our_material(b):14s} {r:4s} at {chess.square_name(sq)} ({what})")
    # A few strong positions picked at random, so we don't describe only the extreme top.
    rng = np.random.default_rng(0)
    lines += ["", "Random strong positions:", ""]
    for i in rng.choice(strong, min(6, len(strong)), replace=False):
        b = chess.Board(fens[i])
        sq, what = site(b, int(where[i]))
        r = {1: "win", 0: "draw", -1: "loss"}[int(tb.result(b))]
        lines.append(f"    {peak[i]:5.2f}  {fens[i]:40s} {our_material(b):14s} {r:4s} at {chess.square_name(sq)} ({what})")
    lines.append("")
    return lines


def main() -> None:
    neurons = pick_neurons()
    fens = discovery_fens()
    if DISCOVERY.exists():
        d = np.load(DISCOVERY)
        peak, where = d["peak"], d["where"]
    else:
        peak, where = run(fens, neurons, label="discovery")
        np.savez_compressed(DISCOVERY, peak=peak, where=where)
    lines = ["# Evidence for describing 50 random neurons", "",
             "Generated by `uv run --group interp src/describe_neurons.py` from the 3,000 *discovery* "
             "positions only (step 1's 3-5 piece positions, all signatures). The descriptions in "
             "`src/neuron_descriptions.py` were written from this file before any test was run.", "",
             "*Lift* lines compare how often something holds among the strong positions with how often "
             "it holds overall. \"Ours\" is the side to move.", ""]
    with Tablebase() as tb:
        for j, (layer, neuron) in enumerate(neurons):
            lines += evidence(layer, neuron, fens, peak[:, j], where[:, j], tb)
    EVIDENCE.write_text("\n".join(lines))
    print(f"\nWrote {EVIDENCE}")


if __name__ == "__main__":
    main()
