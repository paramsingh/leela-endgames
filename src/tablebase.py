"""Ground truth: the Syzygy tablebases.

A tablebase is a precomputed answer for every legal position with a given
set of pieces. It's built backwards from checkmates ("retrograde analysis"):
mark every mate, then every position one move before a mate, and so on until
nothing changes. What's left unmarked is a draw.

Syzygy stores two kinds of file per material combination:
  .rtbw  WDL: is the side to move winning, drawing or losing?
  .rtbz  DTZ: how many moves until the next capture or pawn move, with best
         play? We use it to judge whether a *move* keeps the result.
"""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path

import chess
import chess.syzygy

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "syzygy"


class Result(IntEnum):
    """Outcome with perfect play, from the side to move's point of view."""

    LOSS = -1
    DRAW = 0
    WIN = 1

    @property
    def score(self) -> float:
        """Same scale as Leela's expected score: 1 win, 0.5 draw, 0 loss."""
        return (self + 1) / 2


def result_from_wdl(wdl: int) -> Result:
    """Collapse Syzygy's five WDL values into three results.

    Syzygy distinguishes:
       2  win
       1  "cursed win": mate can be forced, but not before the 50-move rule
          lets the defender claim a draw
       0  draw
      -1  "blessed loss": the mirror image of a cursed win
      -2  loss

    In a real game the 50-move rule applies, so a cursed win is a draw. Leela
    is trained on real games, so we judge it by that standard.
    """
    if wdl == 2:
        return Result.WIN
    if wdl == -2:
        return Result.LOSS
    return Result.DRAW


class Tablebase:
    def __init__(self, path: Path | str = DEFAULT_PATH):
        self.tb = chess.syzygy.open_tablebase(str(path))

    def wdl(self, board: chess.Board) -> int:
        """Raw Syzygy WDL value (-2..2) for the side to move."""
        return self.tb.probe_wdl(board)

    def dtz(self, board: chess.Board) -> int:
        """Plies to the next capture or pawn move (or mate) with best play.

        Positive when the side to move wins, negative when it loses, 0 for a
        draw. Can be one ply too high in some tables (it's stored rounded),
        except where that would change the 50-move-rule verdict.
        """
        return self.tb.probe_dtz(board)

    def result(self, board: chess.Board) -> Result:
        return result_from_wdl(self.wdl(board))

    def move_result(self, board: chess.Board, move: chess.Move) -> Result:
        """The result for the side to move if they play `move`.

        After the move it's the opponent's turn, so we probe the new position
        and flip the sign: the opponent's loss is our win.
        """
        board.push(move)
        try:
            if board.is_checkmate():
                return Result.WIN
            if board.is_stalemate() or board.is_insufficient_material():
                return Result.DRAW
            return Result(-self.result(board))
        finally:
            board.pop()

    def good_moves(self, board: chess.Board) -> set[str]:
        """Moves that keep the best result available (UCI strings).

        In a won position these are all the moves that still win. Note that a
        "good" move here can still be slow: it keeps the win without
        necessarily making progress towards mate.
        """
        best = self.result(board)
        return {
            m.uci() for m in board.legal_moves if self.move_result(board, m) == best
        }

    def close(self) -> None:
        self.tb.close()

    def __enter__(self) -> Tablebase:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
