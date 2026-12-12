"""Sample a cohort per endgame and look at what the tablebase says.

Results are shown from White's point of view (White always has the extra
material in our naming, e.g. KQvKR), so "win" means the stronger side wins.

    uv run src/try_tablebase.py

A sanity check before we bring Leela in: are the cohorts a sensible mix of
wins, draws and losses, or is one endgame (say) 99% wins, which would make
"Leela is 99% accurate" meaningless?
"""

from collections import Counter

import chess

from sampling import sample_cohort
from tablebase import Result, Tablebase

ENDGAMES = ["KPvK", "KQvKR", "KRvKP", "KRPvKR", "KBPvK", "KBNvK", "KPvKP"]
N = 1000

with Tablebase() as tb:
    print(f"{'endgame':8s} {'win':>6s} {'draw':>6s} {'loss':>6s}   {'cursed':>6s}   example")
    for material in ENDGAMES:
        cohort = sample_cohort(material, N)
        wdls = [tb.wdl(b) for b in cohort]
        # The tablebase answers for the side to move. Flip it when Black is to
        # move, so every row reads from White's point of view.
        results = Counter(
            tb.result(b) if b.turn == chess.WHITE else Result(-tb.result(b))
            for b in cohort
        )
        cursed = sum(1 for w in wdls if w in (1, -1))
        print(f"{material:8s} "
              f"{results[Result.WIN] / N:6.0%} {results[Result.DRAW] / N:6.0%} "
              f"{results[Result.LOSS] / N:6.0%}   {cursed:6d}   {cohort[0].fen()}")
