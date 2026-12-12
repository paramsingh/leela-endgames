"""Print Leela's raw evaluation of a few endgame positions.

    uv run src/try_leela.py [path/to/weights.pb.gz]
"""

import sys

import chess

from leela import Leela

POSITIONS = {
    # King and pawn vs king. White wins: the white king is in front of its pawn.
    "KPK, win": "8/8/8/3k4/8/4K3/4P3/8 w - - 0 1",
    # Same material, but Black's king blocks the pawn: a draw.
    "KPK, draw": "8/8/8/8/4k3/8/4P3/4K3 w - - 0 1",
    # Rook pawn, Black king in the corner, and a bishop that can't control
    # the corner (a8 is light, the bishop is dark-squared): a famous draw despite
    # being a bishop and a pawn up.
    "KBPK, wrong bishop": "k7/8/8/8/8/8/P7/K1B5 w - - 0 1",
    # Queen vs rook: winning for the queen, but it takes technique.
    "KQKR": "8/8/3k4/8/8/8/2r5/4K2Q w - - 0 1",
}

weights = sys.argv[1] if len(sys.argv) > 1 else "/opt/homebrew/opt/lc0/libexec/42850.pb.gz"

with Leela(weights) as leela:
    for name, fen in POSITIONS.items():
        # lc0 will happily evaluate an illegal position, so check first.
        assert chess.Board(fen).is_valid(), f"illegal position: {name}"
        ev = leela.evaluate(fen)
        top = sorted(ev.policy.items(), key=lambda kv: -kv[1])[:3]
        print(f"{name:20s} W {ev.win:.2f}  D {ev.draw:.2f}  L {ev.loss:.2f}   "
              f"top moves: {', '.join(f'{m} {p:.0%}' for m, p in top)}")
