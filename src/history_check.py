"""Are the value errors caused by the fake history?

A FEN has no move history, so lc0 fills the network's 7 earlier-position
slots with copies of the current position (HistoryFill=fen_only). Real games
never look like that. Here we re-evaluate every value error from find_gaps.py,
plus the same number of correctly judged positions, with HistoryFill=no
(those slots left empty instead), and count how many are wrong.

    uv run src/history_check.py
"""

import json
import random

from find_gaps import NET, OUT
from gaps import VERDICTS, leela_verdict
from leela import Leela

rows = [json.loads(line) for p in sorted(OUT.glob("*.jsonl")) for line in p.read_text().splitlines()]
errors = [r for r in rows if r["value_error"]]
correct = random.Random(0).sample([r for r in rows if r["value_error"] is False], len(errors))

with Leela(NET, history_fill="no") as leela:
    for name, group in (("value errors", errors), ("correct positions", correct)):
        wrong = sum(VERDICTS[leela_verdict(leela.evaluate(r["fen"]))] != r["truth"] for r in group)
        print(f"{name}: {len(group)}, wrong with HistoryFill=no: {wrong}")
