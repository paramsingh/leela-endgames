"""Summarise results/positions/*.jsonl into reports/gaps.md.

    uv run src/report.py

All results are from the side to move's point of view. "Value error" means
the most likely outcome in Leela's win/draw/loss output isn't the tablebase
result. "Policy error" means Leela's favourite move changes the result
(throws away a win, or turns a draw into a loss). Cursed wins and blessed
losses are kept out of both and summarised on their own.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import chess

from find_gaps import NET, OUT

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "gaps.md"
MIN_JUDGED = 30  # don't rank a signature on fewer judged positions than this


def load() -> list[dict]:
    rows = []
    for path in sorted(OUT.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines()]
    return rows


def pct(num: int, den: int) -> str:
    return f"{num / den:.1%}" if den else "-"


def frac(num: int, den: int) -> str:
    return f"{num}/{den}" if den else "-"


def lichess(fen: str) -> str:
    return "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")


def san(fen: str, uci: str) -> str:
    board = chess.Board(fen)
    return board.san(chess.Move.from_uci(uci))


def side(fen: str) -> str:
    return "White" if fen.split()[1] == "w" else "Black"


def wdl_str(r: dict) -> str:
    return f"W {r['leela_win']:.2f} / D {r['leela_draw']:.2f} / L {r['leela_loss']:.2f}"


def family(material: str) -> str:
    white, black = material.split("v")
    pieces = len(material) - 1
    pawns = "with pawns" if "P" in material else "pawnless"
    shape = "lone king defends" if black == "K" else "both sides have material"
    return f"{pieces} pieces, {pawns}, {shape}"


class Stats:
    """Counts for one group of positions (a signature, a family, or all)."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.n = len(rows)
        judged = [r for r in rows if r["truth"] is not None]
        self.judged = len(judged)
        self.ambiguous = self.n - self.judged
        self.truth = Counter(r["truth"] for r in judged)
        self.value_err = sum(r["value_error"] for r in judged)
        self.err_by_truth = Counter(r["truth"] for r in judged if r["value_error"])
        pol = [r for r in judged if r["policy_error"] is not None]
        self.policy_judged = len(pol)
        self.policy_err = sum(r["policy_error"] for r in pol)
        self.policy_by_truth = Counter(r["truth"] for r in pol)
        self.policy_err_by_truth = Counter(r["truth"] for r in pol if r["policy_error"])

    @property
    def value_rate(self) -> float:
        return self.value_err / self.judged if self.judged else 0.0

    @property
    def policy_rate(self) -> float:
        return self.policy_err / self.policy_judged if self.policy_judged else 0.0


def overview(rows: list[dict]) -> list[str]:
    s = Stats(rows)
    out = [
        "## Overview",
        "",
        f"- {s.n:,} positions across {len({r['material'] for r in rows})} material signatures.",
        f"- {s.ambiguous:,} are cursed wins or blessed losses: set aside, see the last section.",
        f"- **Value head:** wrong outcome on {s.value_err:,} of {s.judged:,} "
        f"({pct(s.value_err, s.judged)}).",
        f"- **Policy head:** top move changes the result in {s.policy_err:,} of "
        f"{s.policy_judged:,} wins and draws ({pct(s.policy_err, s.policy_judged)}).",
        "",
        "### Value head: what Leela says vs the truth",
        "",
        "Rows are the tablebase result, columns Leela's most likely outcome.",
        "",
        "| truth | n | Leela: win | Leela: draw | Leela: loss | error rate |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for truth in ("win", "draw", "loss"):
        group = [r for r in rows if r["truth"] == truth]
        c = Counter(r["verdict"] for r in group)
        err = sum(r["value_error"] for r in group)
        out.append(f"| {truth} | {len(group):,} | {c['win']:,} | {c['draw']:,} | {c['loss']:,} "
                   f"| {pct(err, len(group))} |")
    out += [
        "",
        "### Policy head",
        "",
        "In a lost position every move loses, so the tablebase can't grade the policy there.",
        "",
        "| truth | n | top move keeps result | top move throws it | error rate |"
        " mean policy mass on result-keeping moves |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for truth in ("win", "draw"):
        group = [r for r in rows if r["truth"] == truth]
        err = sum(r["policy_error"] for r in group)
        mass = sum(r["policy_on_good"] for r in group) / len(group) if group else 0
        out.append(f"| {truth} | {len(group):,} | {len(group) - err:,} | {err:,} "
                   f"| {pct(err, len(group))} | {mass:.2f} |")
    return out


def table_header() -> list[str]:
    return [
        "| material | n | truth W/D/L | value err | …in wins | …in draws | …in losses "
        "| policy err (wins) | policy err (draws) | cursed |",
        "|---|--:|---|--:|--:|--:|--:|--:|--:|--:|",
    ]


def table_row(name: str, s: Stats) -> str:
    t = s.truth
    mix = f"{pct(t['win'], s.judged)} / {pct(t['draw'], s.judged)} / {pct(t['loss'], s.judged)}"
    return (
        f"| {name} | {s.n} | {mix} | **{pct(s.value_err, s.judged)}** "
        f"| {frac(s.err_by_truth['win'], t['win'])} "
        f"| {frac(s.err_by_truth['draw'], t['draw'])} "
        f"| {frac(s.err_by_truth['loss'], t['loss'])} "
        f"| {frac(s.policy_err_by_truth['win'], s.policy_by_truth['win'])} "
        f"| {frac(s.policy_err_by_truth['draw'], s.policy_by_truth['draw'])} "
        f"| {s.ambiguous} |"
    )


def by_family(rows: list[dict]) -> list[str]:
    groups = defaultdict(list)
    for r in rows:
        groups[family(r["material"])].append(r)
    stats = sorted(((k, Stats(v)) for k, v in groups.items()), key=lambda kv: -kv[1].value_rate)
    return [
        "## By family",
        "",
        "A coarse grouping first: how many pieces, whether there are pawns, and whether the "
        "weaker side has anything besides its king.",
        "",
        *table_header(),
        *(table_row(k, s) for k, s in stats),
    ]


def by_signature(sig_stats: dict[str, Stats]) -> list[str]:
    ranked = sorted(sig_stats.items(), key=lambda kv: (-kv[1].value_rate, -kv[1].policy_rate))
    return [
        "## By material signature",
        "",
        "Sorted by value error rate. White has the first-named material; the side to move is "
        "random, so \"win\" can be either side's. The `…in wins` columns are "
        "errors / positions with that true result (side to move's view).",
        "",
        *table_header(),
        *(table_row(m, s) for m, s in ranked),
    ]


def value_examples(sig_stats: dict[str, Stats], top: int = 12, per: int = 3) -> list[str]:
    eligible = [(m, s) for m, s in sig_stats.items() if s.judged >= MIN_JUDGED and s.value_err]
    ranked = sorted(eligible, key=lambda kv: -kv[1].value_rate)[:top]
    out = [
        "## Value-head errors: examples",
        "",
        f"The {top} signatures with the highest value error rate, and the {per} errors in each "
        "where Leela was most confident (lowest probability on the true result).",
    ]
    for m, s in ranked:
        errs = sorted((r for r in s.rows if r["value_error"]), key=lambda r: r["p_truth"])[:per]
        out += ["", f"### {m}: {pct(s.value_err, s.judged)} wrong", ""]
        for r in errs:
            out.append(
                f"- [`{r['fen']}`]({lichess(r['fen'])}) {side(r['fen'])} to move. "
                f"Truth: **{r['truth']}**. Leela: {wdl_str(r)}."
            )
    return out


def policy_examples(sig_stats: dict[str, Stats], top: int = 12, per: int = 3) -> list[str]:
    eligible = [(m, s) for m, s in sig_stats.items()
                if s.policy_judged >= MIN_JUDGED and s.policy_err]
    ranked = sorted(eligible, key=lambda kv: -kv[1].policy_rate)[:top]
    out = [
        "## Policy-head errors: examples",
        "",
        f"The {top} signatures where the top move most often changes the result, and the {per} "
        "errors in each where Leela was most sure of the bad move.",
    ]
    for m, s in ranked:
        errs = sorted((r for r in s.rows if r["policy_error"]), key=lambda r: -r["top_move_prob"])
        out += ["", f"### {m}: {pct(s.policy_err, s.policy_judged)} of top moves change the result", ""]
        for r in errs[:per]:
            good = ", ".join(san(r["fen"], u) for u in r["good_moves"][:6])
            more = "…" if len(r["good_moves"]) > 6 else ""
            out.append(
                f"- [`{r['fen']}`]({lichess(r['fen'])}) {side(r['fen'])} to move, a **{r['truth']}**. "
                f"Leela plays **{san(r['fen'], r['top_move'])}** ({r['top_move_prob']:.0%}), "
                f"which leads to a {r['top_move_result']}. "
                f"{r['policy_on_good']:.0%} of its policy is on moves that keep the "
                f"{r['truth']} ({good}{more})."
            )
    return out


def cursed(rows: list[dict]) -> list[str]:
    amb = [r for r in rows if r["truth"] is None]
    out = [
        "## Cursed wins and blessed losses",
        "",
        "A cursed win can be forced, but not before the defender can claim a draw under the "
        "50-move rule. A blessed loss is the same position from the defender's side. Neither "
        "counts above. Here is what Leela makes of them. Under the rules Leela was trained on, "
        "\"draw\" is the right answer for both.",
        "",
    ]
    if not amb:
        return out + ["None in this sample."]
    out += ["| material | cursed wins | Leela: win / draw / loss | blessed losses "
            "| Leela: win / draw / loss |", "|---|--:|---|--:|---|"]
    by_m = defaultdict(list)
    for r in amb:
        by_m[r["material"]].append(r)
    for m, rs in sorted(by_m.items(), key=lambda kv: -len(kv[1])):
        cells = []
        for wdl in (1, -1):
            g = [r for r in rs if r["wdl"] == wdl]
            c = Counter(r["verdict"] for r in g)
            cells += [str(len(g)), f"{c['win']} / {c['draw']} / {c['loss']}" if g else "-"]
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    out += ["", "Examples:", ""]
    for r in sorted(amb, key=lambda r: r["material"])[:6]:
        kind = "cursed win" if r["wdl"] == 1 else "blessed loss"
        out.append(f"- [`{r['fen']}`]({lichess(r['fen'])}) {side(r['fen'])} to move, a {kind}. "
                   f"Leela: {wdl_str(r)}.")
    return out


def search_section() -> list[str]:
    """Does a little search fix the mistakes? Needs results/search_check.jsonl
    from search_check.py (idea from PR #6)."""
    path = ROOT / "results" / "search_check.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    out = [
        "## Does a little search fix the mistakes?",
        "",
        "Every position above where the raw network was wrong, re-run with lc0 searching 100 "
        "nodes, and 1,000 nodes for whatever 100 didn't fix (exactly that many: smart pruning "
        "off). \"Fixed\" = the search value's most likely outcome is the true one, or the move "
        "lc0 would play keeps the result. We don't re-check whether a position fixed at 100 "
        "nodes stays fixed at 1,000. Idea from PR #6.",
        "",
        "| mistake | n | fixed by 100 nodes | fixed by 1,000 | still wrong at 1,000 |",
        "|---|--:|--:|--:|--:|",
    ]

    def tally(group, key):
        at100 = sum(bool(r[f"{key}_ok_100"]) for r in group)
        at1000 = sum(bool(r.get(f"{key}_ok_1000")) for r in group if not r[f"{key}_ok_100"])
        return at100, at1000, len(group) - at100 - at1000

    groups = [
        ("value: wrong outcome", [r for r in rows if r["value_error"]], "value"),
        ("value: confidently wrong (< 20% on the truth)",
         [r for r in rows if r["value_error"] and r["p_truth"] < 0.2], "value"),
        ("policy: top move changes the result", [r for r in rows if r["policy_error"]], "move"),
    ]
    for name, group, key in groups:
        if group:
            a, b, c = tally(group, key)
            out.append(f"| {name} | {len(group)} | {a} ({a / len(group):.0%}) | {b} | **{c}** |")

    survivors = [r for r in rows
                 if (r["value_error"] and not r["value_ok_100"] and not r.get("value_ok_1000"))
                 or (r["policy_error"] and not r["move_ok_100"] and not r.get("move_ok_1000"))]
    by_m = Counter(r["material"] for r in survivors)
    out += ["", f"{len(survivors)} positions are still wrong after 1,000 nodes"
            + (": " + ", ".join(f"{m} {k}" for m, k in by_m.most_common(8)) + "." if survivors else ".")]
    if survivors:
        out += ["", "Examples (truth, then the 1,000-node search's W/D/L and move):", ""]
        for r in survivors[:8]:
            w = r.get("wdl_1000") or r["wdl_100"]
            mv = r.get("best_move_1000") or r["best_move_100"]
            out.append(f"- [`{r['fen']}`]({lichess(r['fen'])}) {r['material']}, {side(r['fen'])} to "
                       f"move, a **{r['truth']}**. Search: W {w[0]:.2f} / D {w[1]:.2f} / L {w[2]:.2f}, "
                       f"plays {san(r['fen'], mv)}.")
    return out


def main() -> None:
    rows = load()
    if not rows:
        raise SystemExit("No results yet: run src/find_gaps.py first.")
    by_m = defaultdict(list)
    for r in rows:
        by_m[r["material"]].append(r)
    sig_stats = {m: Stats(rs) for m, rs in by_m.items()}
    n_per = Counter(len(rs) for rs in by_m.values()).most_common(1)[0][0]

    lines = [
        "# Where Leela's network misjudges endgames",
        "",
        f"Network `{NET.name}`, one evaluation per position (no search). Ground truth: "
        f"Syzygy 3-4-5 piece tablebases. {n_per} quiet random positions per material "
        "signature (no check, no capture available), halfmove clock 0.",
        "",
        "Generated by `uv run src/find_gaps.py && uv run src/report.py`.",
        "",
        *overview(rows),
        "",
        *by_family(rows),
        "",
        *by_signature(sig_stats),
        "",
        *value_examples(sig_stats),
        "",
        *policy_examples(sig_stats),
        "",
        *cursed(rows),
        "",
        *search_section(),
        "",
    ]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines))
    print(f"Wrote {REPORT} ({len(rows):,} positions)")


if __name__ == "__main__":
    main()
