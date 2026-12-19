"""Decode the network's 1,858 policy logits into moves.

lc0's policy index lists, for each from-square a1..h8, every square a queen
or knight could reach from it on an empty board (in square order): 1,792
moves. Knight promotions use those plain moves. Then 66 promotions to
queen, rook and bishop: for each pawn on the 7th rank, each of its three
targets, in that order.
Everything is from the side to move's view (the board flipped for Black).
Checked against lc0's own policy output in check_policy() (run this file).
"""

from __future__ import annotations

import chess
import numpy as np

PROMOTION_ORDER = "qrb"


def _moves() -> list[str]:
    moves = []
    for f in range(64):
        fr, ff = divmod(f, 8)
        dests = []
        for t in range(64):
            tr, tf = divmod(t, 8)
            dr, df = tr - fr, tf - ff
            if (dr, df) == (0, 0):
                continue
            if dr == 0 or df == 0 or abs(dr) == abs(df) or {abs(dr), abs(df)} == {1, 2}:
                dests.append(t)
        moves += [chess.square_name(f) + chess.square_name(t) for t in dests]
    for ff in range(8):
        for df in (-1, 0, 1):
            if 0 <= ff + df < 8:
                moves += [chess.square_name(48 + ff) + chess.square_name(56 + ff + df) + p
                          for p in PROMOTION_ORDER]
    return moves


MOVES = _moves()
INDEX = {m: i for i, m in enumerate(MOVES)}
assert len(MOVES) == 1858


def _flip(uci: str) -> str:
    f, t = chess.parse_square(uci[:2]), chess.parse_square(uci[2:4])
    return chess.square_name(chess.square_mirror(f)) + chess.square_name(chess.square_mirror(t)) + uci[4:]


def move_index(board: chess.Board, move: chess.Move) -> int:
    uci = move.uci()
    if move.promotion == chess.KNIGHT:
        uci = uci[:4]
    if board.turn == chess.BLACK:
        uci = _flip(uci)
    return INDEX[uci]


def legal_policy(board: chess.Board, logits: np.ndarray) -> dict[str, float]:
    """Softmax over the legal moves, keyed by UCI."""
    moves = list(board.legal_moves)
    z = np.array([logits[move_index(board, m)] for m in moves], dtype=np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    return {m.uci(): float(q) for m, q in zip(moves, p)}


def check_policy(n: int = 30) -> None:
    import json
    from pathlib import Path

    from leela import Leela
    from net import LeelaNet
    root = Path(__file__).resolve().parent.parent
    fens = [json.loads(line)["fen"] for line in (root / "results/positions/KBPvKQ.jsonl").open()][:n // 2]
    fens += [json.loads(line)["fen"] for line in (root / "results/positions/KPvK.jsonl").open()][:n // 2]
    fens += ["8/1P6/8/8/8/2k5/8/K7 w - - 0 1", "8/8/8/8/8/2K5/1p6/k7 b - - 0 1", "8/6P1/8/8/8/2k5/8/K7 w - - 0 1"]
    net = LeelaNet()
    lc0 = Leela(root / "data/nets/768x15x24h-t82-swa-7464000.pb.gz")
    worst = 0.0
    for fen in fens:
        b = chess.Board(fen)
        ours = legal_policy(b, net.policy([b])[0])
        theirs = lc0.evaluate(fen).policy
        worst = max(worst, max(abs(ours[m] - theirs.get(m, 0)) for m in ours))
    print(f"{len(fens)} positions, worst |p_ours - p_lc0| = {worst:.4f}")


if __name__ == "__main__":
    check_policy()
