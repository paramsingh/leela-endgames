"""Step 1: where does Leela's raw network disagree with the tablebase?

    uv run src/find_gaps.py [--n 500] [--weights data/nets/....pb.gz]

For each endgame cohort we ask the raw network (no search) for its
evaluation and its favourite move, and compare both with the tablebase.
For the positions it gets badly wrong, we also run a small search (100 and
1,000 nodes) to see which mistakes search fixes and which survive.

Writes results/gaps.csv (one row per position) and results/report.md.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import chess

from leela import Leela
from sampling import sample_cohort
from tablebase import Result, Tablebase

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "data" / "nets" / "768x15x24h-t82-swa-7464000.pb.gz"

ENDGAMES = [
    # pawn endings
    "KPvK", "KPvKP",
    # rook endings
    "KRvKP", "KRPvKR", "KRvKB", "KRvKN",
    # queen endings
    "KQvKR", "KQvKP",
    # minor pieces
    "KBPvK", "KBNvK", "KBBvK", "KNNvK",
]

SEARCH_NODES = [100, 1000]

# "Confidently wrong": the network gives the true result less than this
# probability. A 50/50 guess is uncertain; 10% on the truth is a real miss.
CONFIDENT_WRONG = 0.10


def predicted(win: float, draw: float, loss: float) -> Result:
    """The result Leela thinks is most likely."""
    return max((win, Result.WIN), (draw, Result.DRAW), (loss, Result.LOSS))[1]


def prob_of(result: Result, win: float, draw: float, loss: float) -> float:
    return {Result.WIN: win, Result.DRAW: draw, Result.LOSS: loss}[result]


def lichess_link(fen: str) -> str:
    return "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")


def evaluate_cohort(leela: Leela, tb: Tablebase, material: str, n: int) -> list[dict]:
    rows = []
    for board in sample_cohort(material, n):
        fen = board.fen()
        truth = tb.result(board)
        good = tb.good_moves(board)
        ev = leela.evaluate(fen)
        p_truth = prob_of(truth, ev.win, ev.draw, ev.loss)
        row = {
            "material": material,
            "fen": fen,
            "side_to_move": "white" if board.turn == chess.WHITE else "black",
            "tb_result": truth.name,
            "leela_win": round(ev.win, 4),
            "leela_draw": round(ev.draw, 4),
            "leela_loss": round(ev.loss, 4),
            "leela_predicted": predicted(ev.win, ev.draw, ev.loss).name,
            "p_truth": round(p_truth, 4),
            # How far the expected score is from the true score, 0..1.
            "value_error": round(abs(ev.expected_score - truth.score), 4),
            "confident_wrong": p_truth < CONFIDENT_WRONG,
            "top_move": ev.top_move,
            "top_move_ok": ev.top_move in good,
            # How much of the policy sits on moves that keep the result.
            "policy_on_good": round(sum(ev.policy.get(m, 0) for m in good), 4),
            "n_good_moves": len(good),
            "n_legal_moves": board.legal_moves.count(),
        }
        # Does a bit of search fix the mistakes? Only checked where the raw
        # network is badly wrong, because search is slow.
        for nodes in SEARCH_NODES:
            key = f"p_truth_{nodes}n"
            if row["confident_wrong"] or not row["top_move_ok"]:
                s = leela.evaluate(fen, nodes=nodes)
                row[key] = round(prob_of(truth, s.win, s.draw, s.loss), 4)
                row[f"move_ok_{nodes}n"] = s.best_move in good
            else:
                row[key] = ""
                row[f"move_ok_{nodes}n"] = ""
        rows.append(row)
    return rows


def pct(x: float) -> str:
    return f"{x:.1%}"


def write_report(rows: list[dict], path: Path) -> None:
    by_material: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_material[r["material"]].append(r)

    out = ["# Step 1: Leela's raw network vs the tablebase", ""]
    out += [
        "One row per endgame. *Accuracy by true result* asks: of the positions",
        "that really are wins (draws, losses for the side to move), how often",
        "did Leela's most likely result match? That avoids the base-rate trap",
        "where an endgame is 99% wins.",
        "",
        "| endgame | n | win acc | draw acc | loss acc | confidently wrong | mean value error | top move keeps result |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for material, rs in by_material.items():
        def acc(res: str) -> str:
            sub = [r for r in rs if r["tb_result"] == res]
            if not sub:
                return "–"
            hit = sum(r["leela_predicted"] == res for r in sub)
            return f"{hit / len(sub):.0%} ({len(sub)})"
        cw = sum(r["confident_wrong"] for r in rs) / len(rs)
        ve = sum(r["value_error"] for r in rs) / len(rs)
        mv = sum(r["top_move_ok"] for r in rs) / len(rs)
        out.append(f"| {material} | {len(rs)} | {acc('WIN')} | {acc('DRAW')} | {acc('LOSS')} "
                   f"| {pct(cw)} | {ve:.3f} | {pct(mv)} |")

    # Does search fix the confident mistakes?
    wrong = [r for r in rows if r["confident_wrong"]]
    out += ["", "## Does search fix the confident mistakes?", ""]
    if wrong:
        out += ["Share of confidently wrong positions where, after search, Leela gives",
                f"the true result at least {CONFIDENT_WRONG:.0%}:", ""]
        for nodes in SEARCH_NODES:
            fixed = sum(r[f"p_truth_{nodes}n"] >= CONFIDENT_WRONG for r in wrong)
            out.append(f"- {nodes} nodes: {fixed}/{len(wrong)} fixed")
    else:
        out.append("No confidently wrong positions.")

    bad_moves = [r for r in rows if not r["top_move_ok"]]
    out += ["", "## Does search fix the bad moves?", ""]
    if bad_moves:
        out += ["Positions where the network's top move throws away the result:", ""]
        for nodes in SEARCH_NODES:
            fixed = sum(bool(r[f"move_ok_{nodes}n"]) for r in bad_moves)
            out.append(f"- {nodes} nodes: {fixed}/{len(bad_moves)} fixed")
    else:
        out.append("No bad top moves.")

    # The worst examples: confident mistakes that survive 1,000 nodes first.
    worst = sorted(
        wrong,
        key=lambda r: (r[f"p_truth_{SEARCH_NODES[-1]}n"], r["p_truth"]),
    )[:25]
    out += ["", "## Worst confident mistakes", "",
            "Sorted so that mistakes search *doesn't* fix come first.", "",
            "| endgame | truth | Leela W/D/L | P(truth) raw | 100n | 1000n | position |",
            "|---|---|---|---|---|---|---|"]
    for r in worst:
        out.append(
            f"| {r['material']} | {r['tb_result'].lower()} "
            f"| {r['leela_win']:.2f}/{r['leela_draw']:.2f}/{r['leela_loss']:.2f} "
            f"| {r['p_truth']:.2f} | {r['p_truth_100n']:.2f} | {r['p_truth_1000n']:.2f} "
            f"| [{r['fen']}]({lichess_link(r['fen'])}) |"
        )
    path.write_text("\n".join(out) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500, help="positions per endgame")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--endgames", nargs="*", default=ENDGAMES)
    args = parser.parse_args()

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    rows: list[dict] = []
    with Leela(args.weights) as leela, Tablebase() as tb:
        for material in args.endgames:
            cohort_rows = evaluate_cohort(leela, tb, material, args.n)
            rows += cohort_rows
            wrong = sum(r["confident_wrong"] for r in cohort_rows)
            print(f"{material:8s} done: {wrong} confidently wrong of {len(cohort_rows)}", flush=True)

    with open(results / "gaps.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(rows, results / "report.md")
    print(f"Wrote {results / 'gaps.csv'} and {results / 'report.md'}")


if __name__ == "__main__":
    main()
