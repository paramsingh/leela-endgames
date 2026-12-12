"""Does our PyTorch copy of the network match lc0?

Runs the same positions through lc0 (no search) and through net.py, and
compares the win/draw/loss output. A mismatch almost always means the input
encoding is wrong: a flipped board, a missing plane, the clock scaled
differently. We include both sides to move and a few halfmove clocks, since
those are the parts of the encoding that are easy to get wrong.

    uv run --group interp src/check_against_lc0.py
"""

import random

import numpy as np

from leela import Leela
from net import PB, LeelaNet
from sampling import sample_cohort

boards = []
for material in ["KPvK", "KRPvKR", "KQvKR", "KBNvK"]:
    boards += sample_cohort(material, 25, seed=7)
rng = random.Random(0)
for b in boards[::3]:  # a third of them get a non-zero halfmove clock
    b.halfmove_clock = rng.choice([10, 50, 90])

net = LeelaNet()
ours = net.wdl(boards)
with Leela(PB) as lc0:
    theirs = np.array([[e.win, e.draw, e.loss] for e in (lc0.evaluate(b.fen()) for b in boards)])

diff = np.abs(ours - theirs).max(axis=1)
print(f"{len(boards)} positions: max |difference| in W/D/L = {diff.max():.4f}, "
      f"mean = {diff.mean():.5f}")
worst = int(diff.argmax())
print(f"worst: {boards[worst].fen()}  ours {ours[worst].round(3)}  lc0 {theirs[worst].round(3)}")
# lc0 prints D with 3 decimals, so differences up to ~0.001 are rounding.
assert diff.max() < 0.01, "PyTorch net disagrees with lc0: check the input encoding"
print("OK: matches lc0")
