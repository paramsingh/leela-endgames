"""Step 1: where is Leela's network wrong about endgames?

For every 3-, 4- and 5-piece material signature that has a tablebase, sample
a cohort of quiet random positions, ask Leela's network (no search) for its
value and policy, and compare with the tablebase. One JSON line per position
goes to results/positions/<material>.jsonl. A signature whose file already
exists is skipped, so an interrupted run picks up where it stopped.

    uv run src/find_gaps.py                 # all signatures, 300 positions each
    uv run src/find_gaps.py --n 50 KRPvKR KQvKR
    uv run src/report.py                    # then summarise

Speed: one lc0 process does ~5 positions/s on 4 CPU cores. Several
single-threaded processes in parallel do much better, so we run --workers of
them (each with its own lc0).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from gaps import compare
from leela import Leela
from sampling import sample_cohort
from tablebase import DEFAULT_PATH as TB_PATH
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
NET = ROOT / "data" / "nets" / "768x15x24h-t82-swa-7464000.pb.gz"
OUT = ROOT / "results" / "positions"


def all_signatures() -> list[str]:
    """Every material signature we have a WDL table for, minus the ones that
    are always a dead draw (lone minor piece: KBvK, KNvK)."""
    names = sorted(p.stem for p in TB_PATH.glob("*.rtbw"))
    return [m for m in names if m not in ("KBvK", "KNvK")]


_leela: Leela | None = None
_tb: Tablebase | None = None


def _init_worker(net: str) -> None:
    global _leela, _tb
    _leela = Leela(net)
    _tb = Tablebase()


def _run_signature(args: tuple[str, int, int]) -> tuple[str, int, float]:
    material, n, seed = args
    start = time.time()
    try:
        cohort = sample_cohort(material, n, seed=seed)
    except RuntimeError:
        # Some signatures (e.g. KQQQvK) almost never produce a quiet position.
        return material, 0, 0.0
    rows = [compare(material, b, _leela, _tb).to_dict() for b in cohort]
    tmp = OUT / f"{material}.jsonl.part"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(OUT / f"{material}.jsonl")
    return material, len(rows), time.time() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("materials", nargs="*", help="default: every signature")
    parser.add_argument("--n", type=int, default=300, help="positions per signature")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--net", default=str(NET))
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    materials = args.materials or all_signatures()
    todo = [m for m in materials if not (OUT / f"{m}.jsonl").exists()]
    print(f"{len(materials)} signatures, {len(todo)} to do, {args.n} positions each, "
          f"{args.workers} workers")

    # One BLAS thread per lc0 process: 4 processes x 1 thread is ~4x the
    # throughput of 1 process x 4 threads at batch size 1.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(args.net,)) as pool:
        jobs = [(m, args.n, args.seed) for m in todo]
        for i, (m, count, secs) in enumerate(pool.imap_unordered(_run_signature, jobs), 1):
            note = f"{count} positions in {secs:.0f}s" if count else "skipped (no quiet positions)"
            print(f"[{i}/{len(todo)}] {m}: {note}", flush=True)


if __name__ == "__main__":
    main()
