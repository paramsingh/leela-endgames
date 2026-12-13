"""Sample random endgame positions with a given set of pieces.

We want a *cohort* of positions per endgame type (e.g. 1,000 random KRPvKR
positions) so we can measure how often Leela gets that type right.

The method is rejection sampling: drop the pieces on random squares, then
throw the position away if it's illegal or if it's not the kind of position
we want. Simple, and it gives every acceptable position the same chance.
"""

from __future__ import annotations

import random

import chess

PIECE_SYMBOLS = {"K": chess.KING, "Q": chess.QUEEN, "R": chess.ROOK,
                 "B": chess.BISHOP, "N": chess.KNIGHT, "P": chess.PAWN}


def parse_material(material: str) -> list[tuple[chess.Color, chess.PieceType]]:
    """'KRPvKR' -> White K, R, P and Black K, R (Syzygy's naming scheme)."""
    white, black = material.split("v")
    return [(chess.WHITE, PIECE_SYMBOLS[c]) for c in white] + [
        (chess.BLACK, PIECE_SYMBOLS[c]) for c in black
    ]


def is_quiet(board: chess.Board) -> bool:
    """No check and no captures available for the side to move.

    Random placement produces lots of positions where a piece is simply
    hanging. The answer there is "take it", which even a weak network gets
    right and search settles instantly. Those positions tell us nothing about
    whether Leela *understands* the endgame, and they'd flatter its accuracy.
    So by default we keep only quiet positions.
    """
    if board.is_check():
        return False
    return not any(board.is_capture(m) for m in board.legal_moves)


def sample_position(
    material: str, rng: random.Random, quiet: bool = True, max_tries: int = 10_000
) -> chess.Board:
    pieces = parse_material(material)
    for _ in range(max_tries):
        board = chess.Board(None)  # empty board
        squares = rng.sample(chess.SQUARES, len(pieces))
        for (color, piece_type), square in zip(pieces, squares):
            board.set_piece_at(square, chess.Piece(piece_type, color))
        board.turn = rng.choice([chess.WHITE, chess.BLACK])

        # is_valid() rejects pawns on the first or last rank, kings next to
        # each other, and the side *not* to move being in check (it would
        # mean the last move left your own king in check).
        if not board.is_valid():
            continue
        if board.is_game_over():
            continue
        if quiet and not is_quiet(board):
            continue
        return board
    raise RuntimeError(f"couldn't sample a position for {material}")


def sample_cohort(material: str, n: int, seed: int = 0, quiet: bool = True) -> list[chess.Board]:
    """n distinct positions. A fixed seed makes the cohort reproducible."""
    rng = random.Random(f"{material}-{seed}")
    seen: set[str] = set()
    cohort = []
    while len(cohort) < n:
        board = sample_position(material, rng, quiet=quiet)
        if board.fen() not in seen:
            seen.add(board.fen())
            cohort.append(board)
    return cohort
