"""Compare Leela's instant judgement of a position with the tablebase.

For one position we ask two questions:

  Value head:  does the network's win/draw/loss guess match the truth?
  Policy head: does the network's favourite move keep the true result?

Two things could make Leela look wrong when it isn't. This module guards
against both.

1. The 50-move-rule input. Leela sees the halfmove clock (moves since the last
   capture or pawn move) as one of its inputs, and its value head uses it: a
   won position with the clock at 98 is a draw. Syzygy's WDL tables assume the
   clock is 0. So we always give Leela the clock at 0 too, and refuse anything
   else (`check_rule50`). `rule50_sweep.py` shows what happens when we don't.

2. Cursed wins and blessed losses. These are wins (or losses) only if you
   ignore the 50-move rule. Whether Leela "should" call them a win or a draw
   depends on a convention, not on chess understanding, so we label them
   `ambiguous` and keep them out of the error counts. We report what Leela
   thinks of them separately, because that's interesting in its own right.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import chess

from leela import Leela, LeelaEval
from tablebase import Result, Tablebase

VERDICTS = {Result.WIN: "win", Result.DRAW: "draw", Result.LOSS: "loss"}


def check_rule50(board: chess.Board) -> None:
    if board.halfmove_clock != 0:
        raise ValueError(
            f"halfmove clock is {board.halfmove_clock}, but Syzygy WDL assumes 0: {board.fen()}"
        )


def leela_verdict(ev: LeelaEval) -> Result:
    """Leela's most likely outcome (argmax of its win/draw/loss probabilities)."""
    return max(
        (Result.WIN, Result.DRAW, Result.LOSS),
        key=lambda r: {Result.WIN: ev.win, Result.DRAW: ev.draw, Result.LOSS: ev.loss}[r],
    )


def prob_of(ev: LeelaEval, result: Result) -> float:
    return {Result.WIN: ev.win, Result.DRAW: ev.draw, Result.LOSS: ev.loss}[result]


@dataclass
class Comparison:
    """Everything we record about one position. All results are from the
    side to move's point of view."""

    material: str
    fen: str
    wdl: int                 # raw Syzygy value, -2..2
    truth: str | None        # "win" / "draw" / "loss", or None if cursed/blessed
    leela_win: float
    leela_draw: float
    leela_loss: float
    verdict: str             # Leela's argmax
    p_truth: float | None    # probability Leela gave the true result
    value_error: bool | None
    top_move: str
    top_move_prob: float
    top_move_result: str     # what the top move leads to, with perfect play
    good_moves: list[str]    # moves that keep the true result
    policy_on_good: float | None  # policy mass on those moves
    policy_error: bool | None     # None when it can't be judged (see below)

    def to_dict(self) -> dict:
        return asdict(self)


def compare(material: str, board: chess.Board, leela: Leela, tb: Tablebase) -> Comparison:
    check_rule50(board)
    ev = leela.evaluate(board.fen())
    wdl = tb.wdl(board)
    verdict = leela_verdict(ev)
    top = ev.top_move
    top_result = tb.move_result(board, chess.Move.from_uci(top))

    ambiguous = wdl in (1, -1)
    truth = None if ambiguous else tb.result(board)

    good: list[str] = []
    policy_on_good = policy_error = None
    if truth is not None:
        good = sorted(tb.good_moves(board))
        # In a lost position every move loses, so the tablebase can't tell
        # good moves from bad ones (it would need DTZ/DTM: "lose slowly").
        # We only judge the policy in wins and draws.
        if truth != Result.LOSS:
            policy_on_good = sum(ev.policy.get(m, 0.0) for m in good)
            policy_error = top_result != truth

    return Comparison(
        material=material,
        fen=board.fen(),
        wdl=wdl,
        truth=VERDICTS[truth] if truth is not None else None,
        leela_win=ev.win,
        leela_draw=ev.draw,
        leela_loss=ev.loss,
        verdict=VERDICTS[verdict],
        p_truth=prob_of(ev, truth) if truth is not None else None,
        value_error=(verdict != truth) if truth is not None else None,
        top_move=top,
        top_move_prob=ev.policy[top],
        top_move_result=VERDICTS[top_result],
        good_moves=good,
        policy_on_good=policy_on_good,
        policy_error=policy_error,
    )
