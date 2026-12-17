"""Step 2, part 4: a random neuron audit. Are Leela's neurons clean?

L4N859 looked clean: it fires on a square the pawn attacks, and how strongly
it fires tracks the rule-of-the-square race, which the tablebase confirms.
But we found it by ranking 15,360 neurons by correlation with "draw" (within
Black-to-move positions) and reading the best ones. That's the best case. This script asks what a *typical*
neuron looks like.

1. Sample 50 neurons at random, spread evenly over the 15 layers (seed 0).
2. Check each one is alive. Peak activations in KPvK come from the cache
   that neurons_kpvk.py made (6,000 positions). For comparison we also run a
   reference set: 1,500 positions from step 1's other endgames and 1,000
   positions reached by random play from the starting position. A neuron that's
   silent in KPvK but active there can't be judged with KPvK.
3. For each neuron that is active in KPvK, profile it: where on the board it
   peaks, and how its peak follows simple chess features (the result, whose
   move it is, the race margin, king distances, pawn rank, ...). Write that to
   reports/neuron_audit_profiles_kpvk.md, which is what we read to write a job.
4. Score each one: how well does the single best simple fact (crossed with
   the side to move) predict its peak, fit on half the positions and scored
   on the other half? r >= 0.8 is "clean" (L4N859 gets 0.81). Plus where it
   peaks, and L4N859's tablebase test (one threshold calling draws).
5. Write a one-line job for each (JOBS, by hand, from the profiles) and the
   report, reports/neuron_audit_kpvk.md.

    uv run --group interp src/neuron_audit.py
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import chess
import numpy as np

from net import D_MLP, N_LAYERS, LeelaNet, token_square

ROOT = Path(__file__).resolve().parent.parent
KPVK = ROOT / "results" / "kpvk_acts.npz"
REF = ROOT / "results" / "neuron_audit_ref.npz"
PROFILES = ROOT / "reports" / "neuron_audit_profiles_kpvk.md"
REPORT = ROOT / "reports" / "neuron_audit_kpvk.md"
POSITIONS = ROOT / "results" / "positions"

N_NEURONS = 50
SEED = 0
ALIVE = 0.5  # a neuron "fires" in a position if its peak over the squares is above this


def pick_neurons(n: int = N_NEURONS, seed: int = SEED) -> list[tuple[int, int]]:
    """n neurons, as evenly over the layers as n allows (50 = 3 per layer + 5)."""
    rng = np.random.default_rng(seed)
    layers = [layer for _ in range(n // N_LAYERS) for layer in range(N_LAYERS)]
    layers += sorted(rng.choice(N_LAYERS, n - len(layers), replace=False).tolist())
    picked: set[tuple[int, int]] = set()
    out = []
    for layer in layers:
        while True:
            neuron = int(rng.integers(D_MLP))
            if (layer, neuron) not in picked:
                picked.add((layer, neuron))
                out.append((layer, neuron))
                break
    return sorted(out)


# --- the reference set ---------------------------------------------------------

def random_game_positions(n: int, seed: int) -> list[chess.Board]:
    """Positions after 6-60 random plies from the start: crude, but they have
    all the pieces, which KPvK doesn't."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(6, 60)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if not b.is_game_over() and not b.has_legal_en_passant():  # encode() can't do e.p.
            out.append(chess.Board(b.fen()))  # drop the move stack: we feed one position
    return out


def endgame_positions(n: int, seed: int) -> list[chess.Board]:
    rows = []
    for path in sorted(POSITIONS.glob("*.jsonl")):
        if path.stem != "KPvK":
            rows += [json.loads(line)["fen"] for line in path.open()]
    rng = random.Random(seed)
    return [chess.Board(f) for f in rng.sample(rows, n)]


def reference_peaks(neurons: list[tuple[int, int]]) -> dict:
    if REF.exists():
        d = dict(np.load(REF))
        if [tuple(x) for x in d["neurons"].tolist()] == neurons:
            return d
    groups = {"endgames": endgame_positions(1500, SEED), "games": random_game_positions(1000, SEED)}
    layers = sorted({layer for layer, _ in neurons})
    net = LeelaNet()
    out = {"neurons": np.array(neurons)}
    for name, boards in groups.items():
        peaks = np.zeros((len(boards), len(neurons)), dtype=np.float32)
        for start in range(0, len(boards), 64):
            chunk = boards[start:start + 64]
            acts, _ = net.mlp_activations(chunk, layers)  # (b, len(layers), 64, 1024)
            for j, (layer, neuron) in enumerate(neurons):
                peaks[start:start + len(chunk), j] = acts[:, layers.index(layer), :, neuron].max(axis=1)
            print(f"{name} {start + len(chunk)}/{len(boards)}", end="\r", flush=True)
        out[name] = peaks
    np.savez_compressed(REF, **out)
    return out


# --- KPvK features ---------------------------------------------------------------

@dataclass
class Pos:
    board: chess.Board
    wdl: int  # tablebase, side to move

    @property
    def pawn(self) -> int:
        (p,) = self.board.pieces(chess.PAWN, chess.WHITE)  # KPvK: White has the pawn
        return p


def features(p: Pos) -> dict[str, float]:
    b, pawn = p.board, p.pawn
    wk, bk = b.king(chess.WHITE), b.king(chess.BLACK)
    rank, file = chess.square_rank(pawn), chess.square_file(pawn)
    queening = chess.square(file, 7)
    pawn_moves = 7 - rank - (1 if rank == 1 else 0)
    margin = pawn_moves - chess.square_distance(bk, queening) + (0 if b.turn == chess.BLACK else 1)
    front = [chess.square(file, r) for r in range(rank + 1, 8)]
    return {
        "draw (tablebase)": float(p.wdl == 0),
        "Black (defender) to move": float(b.turn == chess.BLACK),
        "race margin (king catches pawn if >= 0)": float(margin),
        "pawn rank": float(rank + 1),
        "rook pawn": float(file in (0, 7)),
        "pawn file: distance from edge": float(min(file, 7 - file)),
        "black king: distance to pawn": float(chess.square_distance(bk, pawn)),
        "black king: distance to queening square": float(chess.square_distance(bk, queening)),
        "white king: distance to pawn": float(chess.square_distance(wk, pawn)),
        "white king: distance to queening square": float(chess.square_distance(wk, queening)),
        "kings: distance apart": float(chess.square_distance(wk, bk)),
        "black king in front of the pawn": float(bk in front),
        "white king ahead of the pawn": float(chess.square_rank(wk) > rank),
        "black king: rank": float(chess.square_rank(bk) + 1),
        "white king: rank": float(chess.square_rank(wk) + 1),
        "black king: distance from edge": float(min(chess.square_file(bk), 7 - chess.square_file(bk),
                                                    chess.square_rank(bk), 7 - chess.square_rank(bk))),
        "white king: distance from edge": float(min(chess.square_file(wk), 7 - chess.square_file(wk),
                                                    chess.square_rank(wk), 7 - chess.square_rank(wk))),
        "in check": float(b.is_check()),
        "legal moves for side to move": float(b.legal_moves.count()),
    }


def peak_site(p: Pos, token: int) -> dict[str, str]:
    """Describe the square a neuron peaked on, several ways."""
    b = p.board
    sq = token_square(token, b.turn == chess.WHITE)
    piece = b.piece_at(sq)
    if piece is None:
        content = "empty"
    else:
        content = ("our " if piece.color == b.turn else "their ") + chess.piece_name(piece.piece_type)

    def offset(frm: int, flip: bool) -> str:
        dr = chess.square_rank(sq) - chess.square_rank(frm)
        df = chess.square_file(sq) - chess.square_file(frm)
        if flip:  # from Black's side, so "+1" is towards Black's back rank... i.e. away from Black
            dr, df = -dr, -df
        return f"{dr:+d},{df:+d}"

    stm_view = sq if b.turn == chess.WHITE else chess.square_mirror(sq)
    return {
        "content": content,
        "from pawn": offset(p.pawn, False),
        "from white king": offset(b.king(chess.WHITE), False),
        "from black king": offset(b.king(chess.BLACK), True),
        "square (side to move's view)": chess.square_name(stm_view),
    }


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.std() < 1e-6 or y.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability a random positive outscores a random negative (ties count half)."""
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def lichess(fen: str) -> str:
    return "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")


RESULT = {1: "win", 0: "draw", -1: "loss"}


# --- profiles: what we read to write a job ------------------------------------------

def load_kpvk() -> tuple[dict, list[Pos], dict[str, np.ndarray]]:
    d = dict(np.load(KPVK))
    pos = [Pos(chess.Board(str(f)), int(w)) for f, w in zip(d["fens"], d["wdl"])]
    feats = [features(p) for p in pos]
    table = {k: np.array([f[k] for f in feats]) for k in feats[0]}
    return d, pos, table


def activity(peaks: np.ndarray) -> float:
    return float(np.mean(peaks > ALIVE))


def profile(layer: int, neuron: int, d: dict, pos: list[Pos], table: dict, ref: dict, j: int) -> list[str]:
    act = d["peak"][:, layer, neuron].astype(np.float32)
    lines = [f"## L{layer}N{neuron}", "",
             f"KPvK: fires in {activity(act):.0%} (99th pct {np.percentile(act, 99):.2f}, max {act.max():.2f}); "
             f"endgames {activity(ref['endgames'][:, j]):.0%} (99th {np.percentile(ref['endgames'][:, j], 99):.2f}); "
             f"random games {activity(ref['games'][:, j]):.0%} (99th {np.percentile(ref['games'][:, j], 99):.2f})", ""]
    if act.max() < ALIVE:
        return lines
    cs = sorted(((corr(act, v), k) for k, v in table.items()), key=lambda t: -abs(t[0]))
    lines.append("Correlations: " + "; ".join(f"{k} {c:+.2f}" for c, k in cs[:6]))
    for color in (chess.WHITE, chess.BLACK):
        sel = np.array([p.board.turn == color for p in pos])
        cs2 = sorted(((corr(act[sel], v[sel]), k) for k, v in table.items()), key=lambda t: -abs(t[0]))
        lines.append(f"  {'White' if color else 'Black'} to move (fires {activity(act[sel]):.0%}): "
                     + "; ".join(f"{k} {c:+.2f}" for c, k in cs2[:5]))
    top = np.argsort(-act)[:max(30, int(0.05 * len(act)))]
    sites = [peak_site(pos[i], int(d["where"][i, layer, neuron])) for i in top]
    for key in sites[0]:
        common = Counter(s[key] for s in sites).most_common(3)
        lines.append(f"Top {len(top)} peak, {key}: " + ", ".join(f"{k} {v}" for k, v in common))
    lines.append("")
    for i in np.argsort(-act)[:6]:
        s = peak_site(pos[i], int(d["where"][i, layer, neuron]))
        lines.append(f"  {act[i]:5.2f} {pos[i].board.fen().split(' 0')[0]:28s} {RESULT[pos[i].wdl]:4s} "
                     f"at {chess.square_name(token_square(int(d['where'][i, layer, neuron]), pos[i].board.turn))} "
                     f"({s['content']}; pawn {s['from pawn']})")
    lines.append("")
    return lines


def write_profiles() -> None:
    neurons = pick_neurons()
    ref = reference_peaks(neurons)
    d, pos, table = load_kpvk()
    lines = ["# Profiles of 50 random neurons in KPvK", "",
             "Generated by `uv run --group interp src/neuron_audit.py`: what we read to write each "
             "neuron's job in `neuron_audit_kpvk.md`. Correlations are of the neuron's peak with simple "
             "features; *top N peak* lines say where it peaks in its top 5% of positions (offsets are "
             "ranks, files from the piece; for the black king, from Black's side). Squares in the "
             "example lines are board squares, as White sees them.", ""]
    for j, (layer, neuron) in enumerate(neurons):
        lines += profile(layer, neuron, d, pos, table, ref, j)
    PROFILES.write_text("\n".join(lines))
    print(f"\nWrote {PROFILES}")


# --- predictors: can one simple description predict the neuron? -------------------
#
# Each predictor is a "lookup": group positions by one simple key (the black
# king's square, the race margin, the tablebase result, ...), and predict a
# neuron's peak in a position by the mean peak of that key's group. We fit the
# means on one half of the positions and score on the other half (Pearson r
# between prediction and the real peak), so a key with many groups can't win
# by memorising. Groups are shrunk towards the overall mean (k = 5 positions)
# so tiny groups don't predict wildly.

def keys(pos: list[Pos], table: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def offset(a: int, b: int) -> int:
        return (chess.square_rank(a) - chess.square_rank(b)) * 16 + chess.square_file(a) - chess.square_file(b)

    wk = np.array([p.board.king(chess.WHITE) for p in pos])
    bk = np.array([p.board.king(chess.BLACK) for p in pos])
    pawn = np.array([p.pawn for p in pos])
    white = np.array([p.board.turn == chess.WHITE for p in pos])
    mirror = np.vectorize(chess.square_mirror)
    ours, theirs = np.where(white, wk, bk), np.where(white, bk, wk)
    return {
        # as the network sees the board: from the side to move, flipped for Black
        "our king's square (as the network sees it)": np.where(white, ours, mirror(ours)),
        "their king's square (as the network sees it)": np.where(white, theirs, mirror(theirs)),
        "the pawn's square (as the network sees it)": np.where(white, pawn, mirror(pawn)),
        "the tablebase result": table["draw (tablebase)"],
        "the race margin": table["race margin (king catches pawn if >= 0)"],
        "the pawn's square": pawn,
        "the white king's square": wk,
        "the black king's square": bk,
        "black king relative to pawn": np.array([offset(b, p) for b, p in zip(bk, pawn)]),
        "white king relative to pawn": np.array([offset(w, p) for w, p in zip(wk, pawn)]),
        "kings relative to each other": np.array([offset(w, b) for w, b in zip(wk, bk)]),
    }


def lookup_r(act: np.ndarray, key: np.ndarray, train: np.ndarray, k: float = 5.0) -> float:
    test = ~train
    mu = act[train].mean()
    pred = np.full(len(act), mu)
    for v in np.unique(key):
        sel = key == v
        tr = sel & train
        n = tr.sum()
        pred[sel] = (act[tr].sum() + k * mu) / (n + k)
    return corr(pred[test], act[test])


def screen(act: np.ndarray, pos: list[Pos], ks: dict[str, np.ndarray], seed: int = SEED) -> dict:
    """Held-out r of every key, each crossed with the side to move: in KPvK the
    side to move is the cheapest fact there is ("do I have the pawn?"), and a
    neuron may well do different things for the two sides. "the side to move"
    alone is a key too, so we can see how much of a neuron is just that switch.
    Also the r within each side, for neurons that fire for one side only."""
    white = np.array([p.board.turn == chess.WHITE for p in pos])
    train = np.random.default_rng(seed).random(len(act)) < 0.5
    out = {"fires": activity(act)}
    out["all"] = {"the side to move": lookup_r(act, white.astype(int), train)}
    out["all"].update({k: lookup_r(act, v * 2 + white, train) for k, v in ks.items()})
    for side, sel in (("White to move", white), ("Black to move", ~white)):
        out[side] = {k: lookup_r(act[sel], v[sel], train[sel]) for k, v in ks.items()}
    return out


def best(screened: dict, scope: str = "all") -> tuple[str, float]:
    return max(screened[scope].items(), key=lambda t: t[1])


def site_consistency(act: np.ndarray, where: np.ndarray, pos: list[Pos]) -> tuple[str, float]:
    """Where a neuron peaks in its top 5% of positions: the single most common
    description (on which piece, or at which offset from which piece), and the
    share of those positions it covers. L4N859: "diagonally in front of the
    pawn", 98%."""
    top = np.argsort(-act)[:max(30, int(0.05 * len(act)))]
    counts: Counter = Counter()
    for i in top:
        site = peak_site(pos[i], int(where[i]))
        for kind in ("content", "from pawn", "from white king", "from black king"):
            if kind == "content" and site[kind] == "empty":
                continue
            counts[(kind, site[kind])] += 1
        (pawn_dr, pawn_df) = map(int, site["from pawn"].split(","))
        if pawn_dr == 1 and abs(pawn_df) == 1:
            counts[("from pawn", "diagonally in front")] += 1
    (kind, value), n = counts.most_common(1)[0]
    return f"{kind}: {value}", n / len(top)


# --- the jobs, hand-written after reading reports/neuron_audit_profiles_kpvk.md ---------
#
# One line per neuron that fires in at least 5% of KPvK positions. "We" / "our"
# is the side to move, as the network sees it. The scores in the report come
# from screen(), not from these words.

JOBS: dict[tuple[int, int], str] = {
    (0, 403): "Sits on our king's square (100%); its size is a lookup on where that king stands.",
    (1, 412): "Rare here. With White to move, on our pawn or the square in front; size roughly follows the pawn's square.",
    (1, 665): "Fires almost everywhere, usually on an empty square in front of the pawn; bigger as the pawn advances.",
    (1, 877): "On the pawn's square (84%); bigger the further the pawn has run and the closer the white king is.",
    (2, 934): "Only when we have the pawn: fires near the pawn, more the farther the defending king is from it, so on wins.",
    (3, 5): "Only when the defender is to move: fires on a corner of White's back rank, more the more clearly the lone king loses the race.",
    (3, 34): "Black to move: always on the square in front of the pawn (100%); size depends on the pawn and the black king.",
    (3, 515): "White to move: on or next to our king; no single fact explains its size.",
    (3, 824): "Black to move: always on the enemy pawn (100%); bigger the farther our king is from it.",
    (5, 8): "White to move: on our pawn (68%), strongest for a rook pawn.",
    (5, 747): "On empty squares two files from a king; no single fact explains it.",
    (5, 994): "Fires in most positions, often on the square in front of the pawn; size loosely follows the pawn's square.",
    (6, 747): "White to move: on the square behind the pawn; bigger when the defending king is near the queening square.",
    (6, 866): "Black to move: on the enemy pawn (97%), strongest for an unadvanced, non-rook pawn.",
    (7, 179): "White to move: on our pawn (82%); bigger when the defending king is far from it.",
    (7, 538): "Rare here. Black to move, on the square in front of the pawn; bigger the further the pawn has run.",
    (7, 647): "Rare here and scattered; nothing fits.",
    (7, 701): "White to move: on an empty square about a knight's move behind the pawn; bigger when the lone king loses the race.",
    (8, 91): "Fires almost everywhere, often diagonally in front of the pawn; size follows the pawn's square (White to move) or the result (Black to move).",
    (8, 556): "Rare here. Black to move, one or two squares ahead of the pawn; size loosely follows the white king's distance.",
    (9, 883): "Rare here. Empty squares near the pawn; weakly follows the race.",
    (9, 972): "Fires almost everywhere, diagonally in front of the pawn (58%) or on the defending king; size follows that king's distance.",
    (10, 22): "Rare here. Black to move, two to four squares up the pawn's file; bigger when the black king is far from the queening square.",
    (10, 957): "Empty squares two ranks from a king; no single fact explains it.",
    (11, 284): "White to move: sits on our king (84%); bigger in won positions.",
    (12, 392): "Fires whenever we have the pawn (White to move). With Black to move it fires rarely, and then on draws.",
    (13, 306): "Rare here. Black to move, on the enemy pawn (64%) or our king; size loosely follows the kings' distance to the pawn.",
    (13, 471): "Fires in half the positions, near the pawn; with White to move, bigger when the lone king wins the race.",
    (14, 2): "Black to move: sits on our (the defending) king (82%); bigger in lost positions.",
}

# Thresholds, fixed before writing the report. 0.8 is "as predictable as L4N859":
# its best key, the tablebase result, scores 0.81 on this test.
CLEAN, MIXED = 0.8, 0.5
NARROW = 0.05  # fires in fewer KPvK positions than this: too few to judge
TRIVIAL = 0.05  # a clean neuron whose best key beats the side to move alone by less than this


def category(fires_kpvk: float, fires_elsewhere: float, r: float) -> str:
    if fires_kpvk < NARROW:
        return "dead" if fires_elsewhere < 0.01 else "too narrow"
    return "clean" if r >= CLEAN else "mixed" if r >= MIXED else "unclear"


def tablebase_test(act: np.ndarray, pos: list[Pos], seed: int = SEED) -> dict:
    """L4N859's test, for any neuron: for one side to move, does one threshold
    on its peak tell draws from wins? Fit the threshold (and which way round)
    on half the positions, score on the other half. We try both sides and keep
    the better (L4N859's was Black to move), but only a side where the neuron
    actually fires in 5% of positions or more: below that we'd be reading
    wiggles near Mish's floor."""
    white = np.array([p.board.turn == chess.WHITE for p in pos])
    is_draw = np.array([p.wdl == 0 for p in pos])
    train_all = np.random.default_rng(seed).random(len(act)) < 0.5
    results = []
    for name, side in (("White to move", white), ("Black to move", ~white)):
        a, draw, train = act[side], is_draw[side], train_all[side]
        if activity(a) < NARROW:
            continue
        best_acc, rule = -1.0, (0.0, True)
        for t in np.quantile(a[train], np.linspace(0.02, 0.98, 49)):
            for above_is_draw in (True, False):
                acc = np.mean(((a[train] > t) == above_is_draw) == draw[train])
                if acc > best_acc:
                    best_acc, rule = acc, (t, above_is_draw)
        t, above_is_draw = rule
        acc = float(np.mean(((a[~train] > t) == above_is_draw) == draw[~train]))
        base = float(max(draw[~train].mean(), 1 - draw[~train].mean()))
        results.append({"side": name, "r_draw": corr(a, draw.astype(float)), "acc": acc, "base": base})
    return max(results, key=lambda x: x["acc"] - x["base"]) if results else {}


def judge(layer: int, neuron: int, d: dict, pos: list[Pos], ks: dict, ref_fires: float | None) -> dict:
    act = d["peak"][:, layer, neuron].astype(np.float32)
    s = screen(act, pos, ks)
    key, r = best(s)
    row = {"name": f"L{layer}N{neuron}", "fires": s["fires"], "key": key, "r": r,
           "r_stm": s["all"]["the side to move"], "r_result": s["all"]["the tablebase result"]}
    row["category"] = category(s["fires"], ref_fires if ref_fires is not None else 1.0, r)
    if row["category"] in ("clean", "mixed", "unclear"):
        row["site"], row["site_share"] = site_consistency(act, d["where"][:, layer, neuron], pos)
        row["tb"] = tablebase_test(act, pos)
    return row


def fmt_tb(row: dict) -> str:
    tb = row.get("tb")
    if not tb:
        return ""
    return f"{tb['side'].split()[0]}: {tb['acc']:.0%} vs {tb['base']:.0%}, r {tb['r_draw']:+.2f}"


def main() -> None:
    from neurons_kpvk import correlations

    neurons = pick_neurons()
    ref = reference_peaks(neurons)
    write_profiles()
    d, pos, table = load_kpvk()
    ks = keys(pos, table)

    rows = []
    for j, (layer, neuron) in enumerate(neurons):
        elsewhere = max(activity(ref["endgames"][:, j]), activity(ref["games"][:, j]))
        row = judge(layer, neuron, d, pos, ks, elsewhere)
        row.update(endgames=activity(ref["endgames"][:, j]), games=activity(ref["games"][:, j]),
                   job=JOBS.get((layer, neuron), ""))
        if row["category"] in ("clean", "mixed", "unclear") and not row["job"]:
            raise SystemExit(f"no job written for {row['name']}")
        rows.append(row)
    anchor = judge(4, 859, d, pos, ks, None)

    # The same rubric on neurons picked for correlating with draw: the 3 per layer whose
    # peak correlates most with "draw" (neurons_kpvk.py).
    corr_draw = correlations(d["peak"], (d["wdl"] == 0).astype(np.float32))
    picked = [(layer, int(n)) for layer in range(N_LAYERS) for n in np.argsort(-np.abs(corr_draw[layer]))[:3]]
    picked_rows = [judge(layer, n, d, pos, ks, None) for layer, n in picked]

    counts = Counter(r["category"] for r in rows)
    trivial = [r for r in rows if r["category"] == "clean" and r["r"] - r["r_stm"] < TRIVIAL]
    judged = [r for r in rows if r["category"] in ("clean", "mixed", "unclear")]
    located = [r for r in judged if r["site_share"] >= 0.8]
    tb_like = [r for r in judged if r["tb"]["acc"] - r["tb"]["base"] >= 0.15]
    picked_counts = Counter(r["category"] for r in picked_rows)

    L = []
    L += ["# A random neuron audit in KPvK", "",
          "Generated by `uv run --group interp src/neuron_audit.py`. 50 MLP neurons drawn at random "
          f"(seed {SEED}), spread over the 15 layers, judged by the rubric below on the 6,000 KPvK "
          "positions from `neurons_kpvk.py`.", "",
          "## Headline", "",
          "| verdict | neurons | |", "|---|--:|---|",
          f"| clean: one simple fact predicts it as well as L4N859's | {counts['clean']} | "
          + ", ".join(r["name"] for r in rows if r["category"] == "clean") + " |",
          f"| mixed: a fact explains part of it | {counts['mixed']} | |",
          f"| unclear: no fact we tried explains it | {counts['unclear']} | |",
          f"| too narrow: fires in under {NARROW:.0%} of KPvK positions but is active elsewhere | "
          f"{counts['too narrow']} | |",
          f"| dead: silent in all 8,500 positions we tried | {counts['dead']} | "
          + ", ".join(r["name"] for r in rows if r["category"] == "dead") + " |", ""]
    L += [f"For comparison, L4N859 (picked by hand, not at random) scores r = {anchor['r']:.2f} ({anchor['key']}), peaks "
          f"{anchor['site_share']:.0%} of the time at one site ({anchor['site']}), and one threshold "
          f"calls draws on {fmt_tb(anchor)}. The 45 neurons picked for correlating with draw (top 3 per layer by "
          f"correlation with \"draw\") come out {picked_counts['clean']} clean, {picked_counts['mixed']} "
          f"mixed, {picked_counts['unclear']} unclear.", ""]
    L += [f"- Of the {counts['clean']} clean ones, {len(trivial)} "
          f"({', '.join(r['name'] for r in trivial) or 'none'}) gets almost all its score from the side "
          "to move alone.",
          f"- Where they fire is often cleaner than how much: {len(located)} of the {len(judged)} judged "
          f"neurons peak at one site (on one piece, or at one offset from it) in at least 80% of their "
          "top positions.",
          f"- {len(tb_like)} of the {len(judged)} pass a weak version of L4N859's tablebase test "
          "(one threshold beats always guessing the majority by 15 points or more).", ""]
    L += ["## How we judged", "",
          "1. **Is it alive in KPvK?** A neuron *fires* in a position if its peak over the 64 squares "
          f"is above {ALIVE}. If it fires in under {NARROW:.0%} of KPvK positions we don't judge it: "
          "a few hundred weak activations can't support a job. We checked those against 1,500 "
          "positions from step 1's other endgames and 1,000 random-play positions with every piece, "
          "to tell *silent here* from *dead*.",
          "2. **Can one simple fact predict it?** For each of 12 simple facts (the tablebase result, "
          "the race margin, where each piece stands, where each king stands relative to the pawn, "
          "...), each combined with the side to move, predict the neuron's peak by the average peak "
          "of positions sharing that fact. Fit on half the positions, score on the other half "
          "(Pearson r). The best fact's r is the neuron's score. Clean is "
          f"r ≥ {CLEAN} (L4N859 gets 0.81), mixed is {MIXED}–{CLEAN}, unclear is below {MIXED}.",
          "3. **Where does it fire?** In its top 5% of positions, the single most common site: a "
          "piece, or an offset from a piece.",
          "4. **The tablebase test.** On the side to move where it is most active, fit one threshold "
          "on half the positions to call draws, and score it on the other half against always "
          "guessing the majority.",
          "5. **A one-line job**, hand-written after reading its top positions in "
          "`reports/neuron_audit_profiles_kpvk.md`.", "",
          "The 0.8 bar was chosen to sit at L4N859, after we had seen the scores. Moving it to 0.75 "
          f"would make {sum(0.75 <= r['r'] < CLEAN for r in judged)} more neurons clean; moving it to 0.85 "
          f"would make {sum(CLEAN <= r['r'] < 0.85 for r in judged)} fewer.", ""]
    L += ["## All 50", "",
          "*Fires* is the share of positions where the neuron's peak is above "
          f"{ALIVE}: KPvK / other endgames / random games. *r* is the best simple fact's held-out r; "
          "*side to move* is the r of the side to move alone. *Tablebase* is the threshold test: "
          "accuracy vs. always guessing the majority, and the correlation with draw.", "",
          "| neuron | fires | verdict | best fact | r | side to move | peak site | tablebase | job |",
          "|---|---|---|---|--:|--:|---|---|---|"]
    order = ["clean", "mixed", "unclear", "too narrow", "dead"]
    for row in sorted(rows, key=lambda r: (order.index(r["category"]), -r["r"])):
        fires = f"{row['fires']:.0%} / {row['endgames']:.0%} / {row['games']:.0%}"
        if row["category"] in ("too narrow", "dead"):
            L.append(f"| {row['name']} | {fires} | {row['category']} | | | | | | |")
            continue
        L.append(f"| {row['name']} | {fires} | {row['category']} | {row['key']} | {row['r']:.2f} | "
                 f"{row['r_stm']:.2f} | {row['site']} ({row['site_share']:.0%}) | {fmt_tb(row)} | {row['job']} |")
    L += ["", "## The 45 hand-picked neurons, same rubric", "",
          "| neuron | verdict | best fact | r | side to move | tablebase |", "|---|---|---|--:|--:|---|"]
    for row in sorted(picked_rows, key=lambda r: -r["r"]):
        L.append(f"| {row['name']} | {row['category']} | {row['key']} | {row['r']:.2f} | {row['r_stm']:.2f} | "
                 f"{fmt_tb(row)} |")
    REPORT.write_text("\n".join(L) + "\n")
    print(f"Wrote {REPORT}")
    for k in order:
        print(k, counts[k])


if __name__ == "__main__":
    main()
