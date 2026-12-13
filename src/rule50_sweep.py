"""Does Leela's value head read the 50-move-rule counter?

Take positions the tablebase says are won, and feed them to Leela with the
halfmove clock (FEN field 5) set to 0, 50, 80 and 95. With the clock at h,
the winning side has 100 - h plies to make a capture or pawn move (or mate)
before the defender can claim a draw. DTZ tells us how many plies that takes
with best play, so the true result under the rule is:

    win   if dtz + h <= 100
    draw  otherwise

Syzygy DTZ can be off by one ply (it's stored rounded in some tables), so we
skip positions within 2 plies of the boundary.

This is why find_gaps.py insists on a clock of 0: that's what Syzygy's WDL
tables assume. Feed a different clock and Leela would be *right* to call some
tablebase wins draws, and we'd log those as errors.

    uv run src/rule50_sweep.py [--n 300]
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from find_gaps import NET
from leela import Leela
from sampling import sample_cohort
from tablebase import Tablebase

ENDGAMES = ["KRvK", "KQvKR", "KBNvK"]
CLOCKS = [0, 50, 80, 95]


def with_clock(fen: str, clock: int) -> str:
    fields = fen.split()
    fields[4] = str(clock)
    return " ".join(fields)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300, help="positions sampled per endgame")
    args = parser.parse_args()

    # (clock, true result under the rule) -> list of Leela win probabilities
    wins: dict[tuple[int, str], list[float]] = defaultdict(list)
    called_win: dict[tuple[int, str], int] = defaultdict(int)

    with Tablebase() as tb, Leela(NET) as leela:
        for material in ENDGAMES:
            for board in sample_cohort(material, args.n, seed=50):
                if tb.wdl(board) != 2:
                    continue  # keep only clean wins for the side to move
                dtz = tb.dtz(board)
                for clock in CLOCKS:
                    margin = 100 - (dtz + clock)
                    if abs(margin) <= 2:
                        continue
                    truth = "win" if margin > 0 else "draw"
                    ev = leela.evaluate(with_clock(board.fen(), clock))
                    wins[clock, truth].append(ev.win)
                    called_win[clock, truth] += ev.win > max(ev.draw, ev.loss)

    print("Tablebase wins (clock 0), re-evaluated with the halfmove clock set to h.")
    print("'still won': dtz + h < 100, so the win can be forced in time.")
    print("'drawn by rule': dtz + h > 100, so the defender reaches move 50.\n")
    print("| h | still won: n | mean P(win) | called win | drawn by rule: n | mean P(win) | called win |")
    print("|--:|--:|--:|--:|--:|--:|--:|")
    for clock in CLOCKS:
        cells = []
        for truth in ("win", "draw"):
            ws = wins[clock, truth]
            if ws:
                cells += [str(len(ws)), f"{sum(ws) / len(ws):.2f}",
                          f"{called_win[clock, truth] / len(ws):.0%}"]
            else:
                cells += ["0", "-", "-"]
        print(f"| {clock} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
