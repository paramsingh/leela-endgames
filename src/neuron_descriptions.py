"""Free descriptions of the 50 random neurons, written before any test.

Each description was written from reports/neuron_evidence.md, which only
covers the 3,000 discovery positions. It's one plain-English line, plus a
predicate: the same line written as code, so a test can check it without
anyone judging. Every description says when the neuron fires strongly. A few
also say where it peaks (`site`).

These were committed before test_descriptions.py computed a single held-out
activation. The pass rules below were fixed at the same time.

Pass rules (fixed in advance):

  Held-out: on 3,000 positions the descriptions never saw, the description
  must cover at least 80% of the strong positions (recall), and at least half
  the positions it picks out must be strong (precision). Recall alone would
  pass "there is a king on the board".

  Edits: take up to 12 held-out positions where the neuron is strong and the
  description holds, and edit each one: move one piece, remove one piece
  (not a king), or hand the move to the other side. Keep the legal results
  the tablebase can score. When an edit makes the description false, the
  neuron should stop firing strongly. When the description stays true, the
  neuron should keep firing. Both must happen in at least 70% of edits, with
  at least 10 edits of each kind; with fewer, the edit test can't be run.

  A description passes overall if it passes the held-out test, and passes the
  edit test or can't be edit-tested.

"Our" and "we" mean the side to move, as in the network's own view of the
board. Material counts pawn 1, knight 3, bishop 3, rook 5, queen 9.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import chess

from tablebase import Result, Tablebase

RECALL, PRECISION = 0.8, 0.5
EDIT_RATE, EDIT_MIN, EDIT_BASES = 0.7, 10, 12

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


# --- helpers the predicates are written in ---------------------------------------

def us(b: chess.Board) -> chess.Color:
    return b.turn


def them(b: chess.Board) -> chess.Color:
    return not b.turn


def has(b: chess.Board, color: chess.Color, *pieces: chess.PieceType) -> bool:
    return any(b.pieces(p, color) for p in pieces)


def count(b: chess.Board, color: chess.Color, *pieces: chess.PieceType) -> int:
    return sum(len(b.pieces(p, color)) for p in pieces)


def men(b: chess.Board, color: chess.Color) -> int:
    """Pieces other than the king, pawns included."""
    return count(b, color, chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def majors(b: chess.Board, color: chess.Color) -> int:
    return count(b, color, chess.QUEEN, chess.ROOK)


def material(b: chess.Board, color: chess.Color) -> int:
    return sum(VALUE[p] * len(b.pieces(p, color)) for p in VALUE)


def pawn_on_seventh(b: chess.Board) -> bool:
    """A pawn one step from promoting, either side."""
    return bool(b.pieces(chess.PAWN, chess.WHITE) & chess.BB_RANK_7
                or b.pieces(chess.PAWN, chess.BLACK) & chess.BB_RANK_2)


def result(b: chess.Board, tb: Tablebase) -> Result:
    return tb.result(b)


@dataclass
class Description:
    text: str
    holds: Callable[[chess.Board, Tablebase], bool]
    site: Callable[[chess.Board], set[int]] | None = None  # where it says the peak is
    about_result: bool = False


def squares(b: chess.Board, color: chess.Color | None, *pieces: chess.PieceType) -> set[int]:
    colors = [chess.WHITE, chess.BLACK] if color is None else [color]
    return {sq for c in colors for p in pieces for sq in b.pieces(p, c)}


W, B = chess.WHITE, chess.BLACK
P, N, Bi, R, Q = chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN


# --- the descriptions ------------------------------------------------------------
#
# L0N432, L0N832, L11N554 and L12N835 have fewer than 20 strong discovery
# positions, so they get none.

DESCRIPTIONS: dict[tuple[int, int], Description] = {
    (0, 403): Description(
        "There is a bishop on the board (either side's); it peaks on a bishop.",
        lambda b, tb: has(b, W, Bi) or has(b, B, Bi),
        site=lambda b: squares(b, None, Bi)),
    (1, 412): Description(
        "The opponent has a queen or a rook; it peaks on a queen or rook, mostly theirs.",
        lambda b, tb: has(b, them(b), Q, R),
        site=lambda b: squares(b, None, Q, R)),
    (1, 665): Description(
        "The opponent has a queen, or some pawn is one step from promoting.",
        lambda b, tb: has(b, them(b), Q) or pawn_on_seventh(b)),
    (1, 877): Description(
        "We have a rook; it peaks on our rook.",
        lambda b, tb: has(b, us(b), R),
        site=lambda b: squares(b, b.turn, R)),
    (2, 28): Description(
        "We have pawns and at most a minor piece besides; the opponent has at most one minor piece or pawn.",
        lambda b, tb: has(b, us(b), P) and not has(b, us(b), Q, R) and count(b, us(b), N, Bi) <= 1
        and not has(b, them(b), Q, R) and men(b, them(b)) <= 1),
    (2, 567): Description(
        "We have a knight, no queen or rook, and less material than the opponent.",
        lambda b, tb: has(b, us(b), N) and not has(b, us(b), Q, R)
        and material(b, us(b)) < material(b, them(b))),
    (2, 934): Description(
        "White is to move and wins.",
        lambda b, tb: b.turn == W and result(b, tb) == Result.WIN, about_result=True),
    (3, 5): Description(
        "Black is to move and loses.",
        lambda b, tb: b.turn == B and result(b, tb) == Result.LOSS, about_result=True),
    (3, 34): Description(
        "Some pawn is one step from promoting.",
        lambda b, tb: pawn_on_seventh(b)),
    (3, 515): Description(
        "Our king is on the edge of the board and we have less material than the opponent.",
        lambda b, tb: (chess.square_file(b.king(us(b))) in (0, 7) or chess.square_rank(b.king(us(b))) in (0, 7))
        and material(b, us(b)) < material(b, them(b))),
    (3, 824): Description(
        "Black is to move and White has a pawn; it peaks on that pawn.",
        lambda b, tb: b.turn == B and has(b, W, P),
        site=lambda b: squares(b, W, P)),
    (4, 127): Description(
        "The opponent has a bishop and no queen or rook.",
        lambda b, tb: has(b, them(b), Bi) and not has(b, them(b), Q, R)),
    (4, 621): Description(
        "The opponent has a knight and no queen.",
        lambda b, tb: has(b, them(b), N) and not has(b, them(b), Q)),
    (4, 783): Description(
        "We have a rook and the opponent has a queen.",
        lambda b, tb: has(b, us(b), R) and has(b, them(b), Q)),
    (4, 1004): Description(
        "We have a long-range piece (queen, rook or bishop) and we're not losing; it peaks on that piece.",
        lambda b, tb: has(b, us(b), Q, R, Bi) and result(b, tb) != Result.LOSS,
        site=lambda b: squares(b, b.turn, Q, R, Bi), about_result=True),
    (5, 8): Description(
        "The opponent has a queen and we don't.",
        lambda b, tb: has(b, them(b), Q) and not has(b, us(b), Q)),
    (5, 747): Description(
        "Some pawn is one step from promoting (a weak guess: most strong positions are mixed endings).",
        lambda b, tb: pawn_on_seventh(b)),
    (5, 994): Description(
        "The opponent has a lone queen and we have two pieces or pawns.",
        lambda b, tb: count(b, them(b), Q) == 1 and men(b, them(b)) == 1 and men(b, us(b)) == 2),
    (6, 388): Description(
        "Black is to move, and White has a queen plus at least one more queen or rook.",
        lambda b, tb: b.turn == B and has(b, W, Q) and majors(b, W) >= 2),
    (6, 686): Description(
        "We have a knight and no queen or rook.",
        lambda b, tb: has(b, us(b), N) and not has(b, us(b), Q, R)),
    (6, 747): Description(
        "We have a pawn and the opponent has nothing but pawns.",
        lambda b, tb: has(b, us(b), P) and not has(b, them(b), N, Bi, R, Q)),
    (6, 866): Description(
        "Black is to move, there are no queens or rooks, and White has at least two pieces or pawns.",
        lambda b, tb: b.turn == B and not any(has(b, c, Q, R) for c in (W, B)) and men(b, W) >= 2),
    (7, 179): Description(
        "There are no queens on the board.",
        lambda b, tb: not has(b, W, Q) and not has(b, B, Q)),
    (7, 538): Description(
        "There is a rook on the board (either side's).",
        lambda b, tb: has(b, W, R) or has(b, B, R)),
    (7, 647): Description(
        "The opponent has a knight and no queen or rook.",
        lambda b, tb: has(b, them(b), N) and not has(b, them(b), Q, R)),
    (7, 701): Description(
        "We have a rook and the opponent has no queen.",
        lambda b, tb: has(b, us(b), R) and not has(b, them(b), Q)),
    (8, 91): Description(
        "The position is decisive: not a draw (mostly a loss for the side to move).",
        lambda b, tb: result(b, tb) != Result.DRAW, about_result=True),
    (8, 556): Description(
        "The opponent has a bishop or knight and no queen or rook; it often peaks on that piece.",
        lambda b, tb: has(b, them(b), N, Bi) and not has(b, them(b), Q, R)),
    (8, 662): Description(
        "The opponent has a queen, we don't, and we lose.",
        lambda b, tb: has(b, them(b), Q) and not has(b, us(b), Q) and result(b, tb) == Result.LOSS,
        about_result=True),
    (9, 263): Description(
        "We have a lone queen against two opposing pieces or pawns.",
        lambda b, tb: count(b, us(b), Q) == 1 and men(b, us(b)) == 1 and men(b, them(b)) == 2),
    (9, 573): Description(
        "The opponent has a queen plus another piece or pawn.",
        lambda b, tb: has(b, them(b), Q) and men(b, them(b)) >= 2),
    (9, 883): Description(
        "The opponent has a rook and no queen.",
        lambda b, tb: has(b, them(b), R) and not has(b, them(b), Q)),
    (9, 972): Description(
        "We have less material than the opponent.",
        lambda b, tb: material(b, us(b)) < material(b, them(b))),
    (10, 22): Description(
        "We have a bare king (at most a pawn) against at least two queens or rooks.",
        lambda b, tb: men(b, us(b)) == count(b, us(b), P) <= 1 and majors(b, them(b)) >= 2),
    (10, 630): Description(
        "We have a queen; the opponent has no queen but has a knight, bishop or rook.",
        lambda b, tb: has(b, us(b), Q) and not has(b, them(b), Q) and has(b, them(b), N, Bi, R)),
    (10, 957): Description(
        "We have a knight, bishop, rook or queen, and the opponent has a bare king (at most one pawn).",
        lambda b, tb: has(b, us(b), N, Bi, R, Q) and men(b, them(b)) == count(b, them(b), P) <= 1),
    (11, 284): Description(
        "The side to move wins.",
        lambda b, tb: result(b, tb) == Result.WIN, about_result=True),
    (11, 782): Description(
        "Both sides have a queen, and there is one more piece or pawn on the board.",
        lambda b, tb: has(b, W, Q) and has(b, B, Q) and men(b, W) + men(b, B) == 3),
    (12, 82): Description(
        "Both sides have a queen or a rook.",
        lambda b, tb: has(b, W, Q, R) and has(b, B, Q, R)),
    (12, 392): Description(
        "White is to move and doesn't lose.",
        lambda b, tb: b.turn == W and result(b, tb) != Result.LOSS, about_result=True),
    (13, 306): Description(
        "The opponent has at least two queens or rooks.",
        lambda b, tb: majors(b, them(b)) >= 2),
    (13, 471): Description(
        "Black is to move (no clearer pattern found).",
        lambda b, tb: b.turn == B),
    (13, 686): Description(
        "There are five pieces on the board and the side to move doesn't lose.",
        lambda b, tb: len(b.piece_map()) == 5 and result(b, tb) != Result.LOSS, about_result=True),
    (14, 2): Description(
        "Black is to move and loses against at least two queens or rooks.",
        lambda b, tb: b.turn == B and result(b, tb) == Result.LOSS and majors(b, W) >= 2,
        about_result=True),
    (14, 492): Description(
        "The side to move doesn't win; it often peaks on the opponent's king.",
        lambda b, tb: result(b, tb) != Result.WIN, about_result=True),
    (14, 1021): Description(
        "We have a rook and the opponent has none.",
        lambda b, tb: has(b, us(b), R) and not has(b, them(b), R)),
}
