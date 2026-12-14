"""Step 2, part 5b: test the free descriptions in neuron_descriptions.py.

Run after the descriptions were committed (commit 18d9fd9). Two tests, with
pass rules fixed in neuron_descriptions.py before this file existed:

1. Held-out: does the description pick out the positions where the neuron
   fires strongly, on 3,000 positions it was never written from?
2. Edits: in positions where it fires and the description holds, change one
   thing (move a piece, remove a piece, hand the move over). Does the neuron
   switch off when the description stops holding, and stay on when it still
   holds? Descriptions about the result are checked by the tablebase on
   every edited position.

Writes reports/neuron_descriptions_test.md.

    uv run --group interp src/test_descriptions.py
"""

from __future__ import annotations

import random
from pathlib import Path

import chess
import numpy as np

from describe_neurons import DISCOVERY, discovery_fens, heldout_fens, run, strong_threshold
from net import LeelaNet, token_square
from neuron_audit import pick_neurons
from neuron_descriptions import (DESCRIPTIONS, EDIT_BASES, EDIT_MIN, EDIT_RATE, PRECISION, RECALL,
                                 Description)
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
HELDOUT = ROOT / "results" / "describe_heldout.npz"
REPORT = ROOT / "reports" / "neuron_descriptions_test.md"
DESCRIPTIONS_COMMIT = "18d9fd9"
EDITS_PER_BASE = 25

# PR #9's verdicts for the same neurons (reports/neuron_audit_kpvk.md).
PR9 = {
    "clean": ["L0N403", "L2N934", "L3N5", "L5N8", "L6N866", "L12N392"],
    "unclear": ["L5N747", "L7N647", "L10N957"],
    "dead": ["L0N432", "L0N832"],
    "too narrow": ["L2N28", "L2N567", "L4N127", "L4N621", "L4N783", "L4N1004", "L6N388", "L6N686",
                   "L8N662", "L9N263", "L9N573", "L10N630", "L11N554", "L11N782", "L12N82", "L12N835",
                   "L13N686", "L14N492", "L14N1021"],
}


def pr9_verdict(name: str) -> str:
    for verdict, names in PR9.items():
        if name in names:
            return verdict
    return "mixed"


def edits(board: chess.Board, rng: random.Random, tb: Tablebase) -> list[chess.Board]:
    """One-change variants: every removal of a non-king piece, the other side
    to move, and random single-piece moves to an empty square, up to
    EDITS_PER_BASE. Only legal positions the tablebase can score."""
    out: list[chess.Board] = []

    def keep(b: chess.Board) -> None:
        if b.is_valid() and not b.is_game_over() and len(b.piece_map()) >= 3:
            try:
                tb.result(b)
            except (KeyError, ValueError, chess.syzygy.MissingTableError):
                return
            out.append(b)

    for sq, piece in board.piece_map().items():
        if piece.piece_type != chess.KING:
            b = board.copy()
            b.remove_piece_at(sq)
            keep(b)
    b = board.copy()
    b.turn = not b.turn
    keep(b)
    pieces = list(board.piece_map().items())
    empty = [sq for sq in chess.SQUARES if board.piece_at(sq) is None]
    tries = 0
    while len(out) < EDITS_PER_BASE and tries < 400:
        tries += 1
        sq, piece = rng.choice(pieces)
        to = rng.choice(empty)
        b = board.copy()
        b.remove_piece_at(sq)
        b.set_piece_at(to, piece)
        keep(b)
    return out[:EDITS_PER_BASE]


def peaks_for(net: LeelaNet, boards: list[chess.Board], layer: int, neuron: int) -> np.ndarray:
    out = np.zeros(len(boards), dtype=np.float32)
    for start in range(0, len(boards), 64):
        chunk = boards[start:start + 64]
        acts, _ = net.mlp_activations(chunk, [layer])
        out[start:start + len(chunk)] = acts[:, 0, :, neuron].max(axis=1)
    return out


def test_one(desc: Description, layer: int, neuron: int, t: float, fens: list[str], peak: np.ndarray,
             where: np.ndarray, net: LeelaNet, tb: Tablebase) -> dict:
    boards = [chess.Board(f) for f in fens]
    holds = np.array([desc.holds(b, tb) for b in boards])
    strong = peak >= t
    row = {"n_strong": int(strong.sum()), "n_holds": int(holds.sum())}
    row["recall"] = float(holds[strong].mean()) if strong.any() else float("nan")
    row["precision"] = float(strong[holds].mean()) if holds.any() else float("nan")
    row["heldout_pass"] = bool(strong.any() and holds.any()
                               and row["recall"] >= RECALL and row["precision"] >= PRECISION)
    if desc.site is not None:
        both = np.flatnonzero(strong & holds)
        hits = [token_square(int(where[i]), boards[i].turn == chess.WHITE) in desc.site(boards[i]) for i in both]
        row["site"] = float(np.mean(hits)) if hits else float("nan")

    # Edits
    rng = random.Random(layer * 1024 + neuron)
    bases = np.flatnonzero(strong & holds)
    bases = sorted(rng.sample(list(bases), min(EDIT_BASES, len(bases))))
    edited = [e for i in bases for e in edits(boards[i], rng, tb)]
    row["n_bases"] = len(bases)
    if edited:
        e_peak = peaks_for(net, edited, layer, neuron)
        e_holds = np.array([desc.holds(b, tb) for b in edited])
        e_strong = e_peak >= t
        off, on = ~e_holds, e_holds
        row["n_off"], row["n_on"] = int(off.sum()), int(on.sum())
        row["off_rate"] = float((~e_strong[off]).mean()) if off.any() else float("nan")
        row["on_rate"] = float(e_strong[on].mean()) if on.any() else float("nan")
    else:
        row["n_off"] = row["n_on"] = 0
        row["off_rate"] = row["on_rate"] = float("nan")
    if row["n_off"] >= EDIT_MIN and row["n_on"] >= EDIT_MIN:
        row["edit"] = "pass" if row["off_rate"] >= EDIT_RATE and row["on_rate"] >= EDIT_RATE else "fail"
    else:
        row["edit"] = "n/a"
    row["pass"] = row["heldout_pass"] and row["edit"] != "fail"
    return row


def pct(x: float) -> str:
    return "" if x != x else f"{x:.0%}"


def main() -> None:
    neurons = pick_neurons()
    d = np.load(DISCOVERY)
    thresholds = [strong_threshold(d["peak"][:, j]) for j in range(len(neurons))]
    assert len(discovery_fens()) == len(d["peak"])
    fens = heldout_fens()
    net = LeelaNet()
    if HELDOUT.exists():
        h = np.load(HELDOUT)
        peak, where = h["peak"], h["where"]
    else:
        peak, where = run(fens, neurons, net, label="held-out")
        np.savez_compressed(HELDOUT, peak=peak, where=where)

    rows = []
    with Tablebase() as tb:
        for j, (layer, neuron) in enumerate(neurons):
            name = f"L{layer}N{neuron}"
            desc = DESCRIPTIONS.get((layer, neuron))
            row = {"name": name, "pr9": pr9_verdict(name), "desc": desc}
            if desc is not None:
                row.update(test_one(desc, layer, neuron, thresholds[j], fens, peak[:, j], where[:, j], net, tb))
                print(f"{name}: recall {row['recall']:.2f} precision {row['precision']:.2f} "
                      f"edit {row['edit']} -> {'PASS' if row['pass'] else 'fail'}")
            rows.append(row)

    described = [r for r in rows if r["desc"] is not None]
    passed = [r for r in described if r["pass"]]
    heldout_only = [r for r in described if r["heldout_pass"]]
    recall_only = [r for r in described if r["recall"] >= RECALL]
    judged9 = [r for r in rows if r["pr9"] in ("clean", "mixed", "unclear")]
    passed9 = [r for r in judged9 if r.get("pass")]
    new_jobs = [r for r in passed if r["pr9"] != "clean"]

    L = ["# Free descriptions of 50 random neurons, tested", "",
         f"Generated by `uv run --group interp src/test_descriptions.py`. The descriptions and pass rules "
         f"are in `src/neuron_descriptions.py`, committed in {DESCRIPTIONS_COMMIT} before this test "
         "computed any held-out activation. They were written from `reports/neuron_evidence.md` "
         "(3,000 discovery positions). The tests use 3,000 other positions from the same pool (step 1's "
         "3-5 piece positions, all signatures), plus positions edited from those.", "",
         "## Headline", "",
         f"**{len(passed)} of {len(described)} described neurons pass** "
         f"({len(passed) / len(described):.0%}); {len(rows) - len(described)} of the 50 fire too rarely in "
         "3-5 piece endgames to describe. Counting all 50, that's "
         f"{len(passed)} of 50 ({len(passed) / 50:.0%}).", "",
         "| | share |", "|---|--:|",
         f"| pass both tests (description covers ≥{RECALL:.0%} of strong firing, ≥{PRECISION:.0%} of what it picks out fires strongly, and edits agree) | {len(passed)} / {len(described)} |",
         f"| pass the held-out test (ignoring edits) | {len(heldout_only)} / {len(described)} |",
         f"| cover ≥{RECALL:.0%} of strong firing (ignoring precision and edits) | {len(recall_only)} / {len(described)} |",
         f"| PR #9: clean against 12 fixed facts in KPvK | 6 / 29 |",
         f"| this test, on PR #9's 29 judged neurons | {len(passed9)} / {len(judged9)} |", "",
         "Goodfire's headline for a language model, as quoted to us, is that descriptions predict "
         "strong firing for about 95% of neurons. Their scoring isn't the same as ours (we couldn't check "
         "it here), so read that as a rough reference point, not a like-for-like comparison.", "",
         "## Every neuron", "",
         "*Recall*: share of held-out strong positions where the description holds. *Precision*: share "
         "of positions where it holds that are strong. *Edits off / on*: after one change, share of "
         "edits that switch the description off and also switch the neuron off, and of edits that "
         "keep it true and also keep the neuron on (n in brackets). *Site*: where described, share of "
         "strong positions peaking where the description says.", "",
         "| neuron | PR #9 | description | strong | recall | precision | edits off | edits on | site | verdict |",
         "|---|---|---|--:|--:|--:|--:|--:|--:|---|"]
    for r in sorted(rows, key=lambda r: (r["desc"] is None, not r.get("pass", False), r["name"])):
        if r["desc"] is None:
            L.append(f"| {r['name']} | {r['pr9']} | (fires strongly in under 20 discovery positions) | | | | | | | not described |")
            continue
        verdict = "**pass**" if r["pass"] else ("fail (edits)" if r["heldout_pass"] else "fail")
        L.append(f"| {r['name']} | {r['pr9']} | {r['desc'].text} | {r['n_strong']} | {pct(r['recall'])} | "
                 f"{pct(r['precision'])} | {pct(r['off_rate'])} ({r['n_off']}) | {pct(r['on_rate'])} ({r['n_on']}) | "
                 f"{pct(r.get('site', float('nan')))} | {verdict} |")
    L += ["", "## Jobs the 12 fixed facts missed", "",
          f"{len(new_jobs)} passing neurons weren't clean in PR #9:", ""]
    for r in new_jobs:
        L.append(f"- **{r['name']}** (PR #9: {r['pr9']}): {r['desc'].text}")
    REPORT.write_text("\n".join(L) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
