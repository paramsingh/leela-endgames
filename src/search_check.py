"""Does a little search fix the raw network's endgame mistakes?

Step 1 judged Leela's network with no search. Here we take every position it
got wrong there (value errors, and top moves that changed the result) and let
lc0 search: first 100 nodes, then 1,000 nodes for whatever 100 didn't fix.
A mistake that 100 nodes fixes is "tactical": a few moves of lookahead are
enough to see it. One that survives 1,000 nodes is a deeper misjudgement.

Idea and first version from PR #6 (find-gaps); rebuilt on top of step 1's
results/positions/*.jsonl. One JSON line per position goes to
results/search_check.jsonl, appended as each finishes, so the run resumes.
report.py adds a section to reports/gaps.md when that file exists.

    uv run src/search_check.py [--workers 4]

Slow on CPU: ~20 s per position at 100 nodes, ~100 s at 1,000 nodes.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path


from find_gaps import NET, OUT
from gaps import VERDICTS, leela_verdict
from leela import Leela
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "search_check.jsonl"
NODES = (100, 1000)

_leela: Leela | None = None
_tb: Tablebase | None = None


def _init() -> None:
    global _leela, _tb
    _leela = Leela(NET)
    _tb = Tablebase()


def is_right(row: dict, ev) -> tuple[bool | None, bool | None]:
    """(value right?, move keeps the result?) after search; None if not judged."""
    value_ok = VERDICTS[leela_verdict(ev)] == row["truth"]
    move_ok = ev.best_move in row["good_moves"] if row["truth"] != "loss" else None
    return value_ok, move_ok


def check(row: dict) -> dict:
    out = {"material": row["material"], "fen": row["fen"], "truth": row["truth"],
           "value_error": row["value_error"], "policy_error": bool(row["policy_error"]),
           "p_truth": row["p_truth"]}
    for nodes in NODES:
        ev = _leela.evaluate(row["fen"], nodes=nodes)
        value_ok, move_ok = is_right(row, ev)
        out[f"value_ok_{nodes}"] = value_ok
        out[f"move_ok_{nodes}"] = move_ok
        out[f"best_move_{nodes}"] = ev.best_move
        out[f"wdl_{nodes}"] = [ev.win, ev.draw, ev.loss]
        # Stop as soon as what was wrong is fixed: 1,000 nodes only runs on
        # what 100 nodes didn't fix.
        fixed = (not row["value_error"] or value_ok) and (not row["policy_error"] or move_ok)
        if fixed:
            break
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    rows = [json.loads(line) for p in sorted(OUT.glob("*.jsonl"))
            for line in p.read_text().splitlines()]
    wrong = [r for r in rows if r["value_error"] or r["policy_error"]]
    done = set()
    if RESULTS.exists():
        done = {json.loads(line)["fen"] for line in RESULTS.read_text().splitlines()}
    todo = [r for r in wrong if r["fen"] not in done]
    print(f"{len(wrong)} wrong positions, {len(todo)} to do, {args.workers} workers")

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with mp.Pool(args.workers, initializer=_init) as pool, RESULTS.open("a") as f:
        for i, res in enumerate(pool.imap_unordered(check, todo), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"[{i}/{len(todo)}]", flush=True)


if __name__ == "__main__":
    main()
