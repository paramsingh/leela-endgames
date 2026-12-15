"""Step 2, part 6a: evidence for geometry-aware descriptions of 5 neurons.

PR #10's descriptions named a context each neuron needs (switch it off and
the neuron goes quiet) but not what decides *when* it fires inside that
context: high recall, low precision. Here we look inside the context.

Which neurons: L3N824 (named in the request), plus 4 drawn at random (seed 0)
from the other PR #10 neurons with recall >= 80%, precision < 50% and at least
80 strong discovery positions: L0N403, L7N538, L14N492, L14N1021.

Positions: PR #10's discovery and held-out sets (6,000 positions; both have
been looked at now, so both count as discovery here). The test for this step
uses a fresh set, positions [6000, 9000) of the same shuffled pool, which
nothing has computed.

For each neuron, inside its old context: what separates the positions where it
fires strongly from those where it doesn't? We compute simple geometric
features (where the key piece stands, its distances to the kings, whether it
is attacked, ...) and fit a depth-3 decision tree as a reading aid. The tree is
a tool for the describer, not the description: the description is written
by hand from it and from the examples.

    uv run --group interp src/geometry_evidence.py   # writes reports/geometry_evidence.md
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import chess
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

from describe_neurons import DISCOVERY, discovery_fens, heldout_fens, strong_threshold
from neuron_audit import pick_neurons
from neuron_descriptions import DESCRIPTIONS, material
from tablebase import Tablebase

ROOT = Path(__file__).resolve().parent.parent
HELDOUT = ROOT / "results" / "describe_heldout.npz"
EVIDENCE = ROOT / "reports" / "geometry_evidence.md"

CHOSEN = [(3, 824), (0, 403), (7, 538), (14, 492), (14, 1021)]

# The piece each neuron's old description is about (it peaks on or near it).
# Returns the squares of those pieces in a position.
FOCUS: dict[tuple[int, int], tuple[str, Callable[[chess.Board], list[int]]]] = {
    (3, 824): ("White's pawn(s)", lambda b: list(b.pieces(chess.PAWN, chess.WHITE))),
    (0, 403): ("the bishop(s)", lambda b: list(b.pieces(chess.BISHOP, chess.WHITE) | b.pieces(chess.BISHOP, chess.BLACK))),
    (7, 538): ("the rook(s)", lambda b: list(b.pieces(chess.ROOK, chess.WHITE) | b.pieces(chess.ROOK, chess.BLACK))),
    (14, 492): ("the opponent's king", lambda b: [b.king(not b.turn)]),
    (14, 1021): ("our rook(s)", lambda b: list(b.pieces(chess.ROOK, b.turn))),
}


def rel_rank(sq: int, color: chess.Color) -> int:
    """0 = the owner's back rank, 7 = the far rank."""
    r = chess.square_rank(sq)
    return r if color == chess.WHITE else 7 - r


def edge(sq: int) -> int:
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return min(f, 7 - f, r, 7 - r)


def piece_features(b: chess.Board, sq: int) -> dict[str, float]:
    p = b.piece_at(sq)
    color = p.color
    ours, theirs = b.king(b.turn), b.king(not b.turn)
    enemy_king = b.king(not color)
    att = b.attacks(sq)
    return {
        "is ours": float(color == b.turn),
        "rank from its owner's side": float(rel_rank(sq, color)),
        "distance from the edge": float(edge(sq)),
        "file distance from the edge": float(min(chess.square_file(sq), 7 - chess.square_file(sq))),
        "distance to our king": float(chess.square_distance(sq, ours)),
        "distance to their king": float(chess.square_distance(sq, theirs)),
        "attacked by the other side": float(len(b.attackers(not color, sq))),
        "defended by its own side": float(len(b.attackers(color, sq))),
        "squares it attacks": float(len(att)),
        "attacks the enemy king's neighbourhood": float(len(att & chess.BB_KING_ATTACKS[enemy_king])),
        "on a light square": float(bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[sq])),
    }


def position_features(b: chess.Board, tb: Tablebase) -> dict[str, float]:
    ours, theirs = b.king(b.turn), b.king(not b.turn)
    return {
        "White to move": float(b.turn == chess.WHITE),
        "pieces on the board": float(len(b.piece_map())),
        "material: ours minus theirs": float(material(b, b.turn) - material(b, not b.turn)),
        "result for the side to move (-1/0/1)": float(int(tb.result(b))),
        "kings: distance apart": float(chess.square_distance(ours, theirs)),
        "our king: distance from the edge": float(edge(ours)),
        "their king: distance from the edge": float(edge(theirs)),
        "our king: rank from our side": float(rel_rank(ours, b.turn)),
        "their king: rank from their side": float(rel_rank(theirs, not b.turn)),
        "our legal moves": float(b.legal_moves.count()),
    }


def features(b: chess.Board, focus: list[int], tb: Tablebase) -> dict[str, float]:
    out = position_features(b, tb)
    per = [piece_features(b, sq) for sq in focus]
    for k in per[0]:
        vals = [p[k] for p in per]
        out[f"focus max: {k}"] = max(vals)
        out[f"focus min: {k}"] = min(vals)
    out["focus: how many"] = float(len(focus))
    return out


def main() -> None:
    neurons = pick_neurons()
    fens = discovery_fens() + heldout_fens()
    d, h = np.load(DISCOVERY), np.load(HELDOUT)
    peak = np.concatenate([d["peak"], h["peak"]])
    lines = ["# Evidence for geometry-aware descriptions", "",
             "Generated by `uv run --group interp src/geometry_evidence.py`, from PR #10's 6,000 discovery and "
             "held-out positions. None of the test positions for this step (pool positions 6,000-9,000) "
             "were computed when this was written.", "",
             "For each neuron: inside its PR #10 context, how often it fires strongly; which simple "
             "features separate strong from not; a depth-3 decision tree as a reading aid (leaves show "
             "[not strong, strong] counts); and examples of each.", ""]
    with Tablebase() as tb:
        for layer, neuron in CHOSEN:
            j = neurons.index((layer, neuron))
            t = strong_threshold(d["peak"][:, j])
            desc = DESCRIPTIONS[(layer, neuron)]
            focus_name, focus = FOCUS[(layer, neuron)]
            boards = [chess.Board(f) for f in fens]
            ctx = [i for i, b in enumerate(boards) if desc.holds(b, tb)]
            y = (peak[ctx, j] >= t).astype(int)
            rows = [features(boards[i], focus(boards[i]), tb) for i in ctx]
            names = list(rows[0])
            X = np.array([[r[k] for k in names] for r in rows])
            lines += [f"## L{layer}N{neuron}", "",
                      f"Old description (PR #10): {desc.text}", "",
                      f"Inside that context: {len(ctx)} positions, {y.sum()} strong ({y.mean():.0%}). "
                      f"Focus piece: {focus_name}.", "",
                      "Features most different between strong and not (mean when strong / when not):", ""]
            diffs = []
            for c, k in enumerate(names):
                a, bb = X[y == 1, c], X[y == 0, c]
                sd = X[:, c].std() + 1e-9
                diffs.append(((a.mean() - bb.mean()) / sd, k, a.mean(), bb.mean()))
            for z, k, a, bb in sorted(diffs, key=lambda t: -abs(t[0]))[:10]:
                lines.append(f"- {k}: {a:.2f} / {bb:.2f} (effect {z:+.2f} SD)")
            tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0).fit(X, y)
            text = export_text(tree, feature_names=names, show_weights=True, decimals=1)
            lines += ["", "Decision tree:", "", "```", text.rstrip(), "```", "", "Strong examples:", ""]
            idx = np.array(ctx)
            rng = np.random.default_rng(0)
            for i in rng.choice(idx[y == 1], min(8, int(y.sum())), replace=False):
                lines.append(f"    {peak[i, j]:5.2f}  {fens[i]}")
            lines += ["", "Not-strong examples from the same context:", ""]
            for i in rng.choice(idx[y == 0], min(8, int((y == 0).sum())), replace=False):
                lines.append(f"    {peak[i, j]:5.2f}  {fens[i]}")
            lines.append("")
            print(f"L{layer}N{neuron} done")
    EVIDENCE.write_text("\n".join(lines))
    print(f"Wrote {EVIDENCE}")




# --- square level: the neuron is a function of each square --------------------------
#
# A neuron gives 64 values per position. "Fires strongly" means some square's
# value crosses the threshold. So the natural geometric question is: what is
# true of a *square* (what's on it, what attacks it, how far it is from each
# king) when the neuron fires strongly there? A rule for squares then becomes
# a rule for positions: "it fires when some square is ...".

SQ_ACTS = ROOT / "results" / "geometry_square_acts.npz"
PIECE_NAMES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
               chess.QUEEN: "queen", chess.KING: "king"}


def square_acts(fens: list[str]) -> np.ndarray:
    """(positions, 5 neurons, 64 board squares), squares in python-chess numbering."""
    if SQ_ACTS.exists():
        return np.load(SQ_ACTS)["acts"]
    from net import LeelaNet, token_square
    net = LeelaNet()
    layers = sorted({layer for layer, _ in CHOSEN})
    out = np.zeros((len(fens), len(CHOSEN), 64), dtype=np.float16)
    for start in range(0, len(fens), 64):
        boards = [chess.Board(f) for f in fens[start:start + 64]]
        acts, _ = net.mlp_activations(boards, layers)
        for k, (layer, neuron) in enumerate(CHOSEN):
            a = acts[:, layers.index(layer), :, neuron]
            for bi, b in enumerate(boards):
                for tok in range(64):
                    out[start + bi, k, token_square(tok, b.turn == chess.WHITE)] = a[bi, tok]
        print(f"square acts {start + len(boards)}/{len(fens)}", end="\r", flush=True)
    np.savez_compressed(SQ_ACTS, acts=out)
    return out


def square_features(b: chess.Board, sq: int) -> dict[str, float]:
    me, opp = b.turn, not b.turn
    piece = b.piece_at(sq)
    f = {
        "rank (as the side to move sees it, 0 = our back rank)": float(rel_rank(sq, me)),
        "file distance from the edge": float(min(chess.square_file(sq), 7 - chess.square_file(sq))),
        "distance to our king": float(chess.square_distance(sq, b.king(me))),
        "distance to their king": float(chess.square_distance(sq, b.king(opp))),
        "empty": float(piece is None),
    }
    for color, who in ((me, "our"), (opp, "their")):
        for pt, name in PIECE_NAMES.items():
            f[f"holds {who} {name}"] = float(piece is not None and piece.color == color and piece.piece_type == pt)
            f[f"attacked by {who} {name}"] = float(sum(1 for a in b.attackers(color, sq)
                                                     if b.piece_type_at(a) == pt))
    return f


def square_section(layer: int, neuron: int, k: int, fens: list[str], acts: np.ndarray, t: float,
                   ctx: list[int], rng: np.random.Generator) -> list[str]:
    """Inside the context: sample squares, fit a depth-3 tree on square features."""
    rows, y = [], []
    for i in ctx:
        b = chess.Board(fens[i])
        a = acts[i, k].astype(np.float32)
        hot = [sq for sq in chess.SQUARES if a[sq] >= t]
        cold = [sq for sq in chess.SQUARES if a[sq] < t]
        picks = hot + list(rng.choice(cold, min(len(cold), 4), replace=False))
        for sq in picks:
            rows.append(square_features(b, int(sq)))
            y.append(int(a[sq] >= t))
    names = list(rows[0])
    X = np.array([[r[n] for n in names] for r in rows])
    y = np.array(y)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0).fit(X, y)
    text = export_text(tree, feature_names=names, show_weights=True, decimals=1)
    hot_rows = X[y == 1]
    top = sorted(((hot_rows[:, c].mean() - X[y == 0, c].mean(), n, hot_rows[:, c].mean(), X[y == 0, c].mean())
                  for c, n in enumerate(names)), key=lambda t: -abs(t[0]))[:10]
    lines = ["Square level (all strong squares in context positions, plus 4 random other squares each). "
             "Mean on strong squares / on other squares:", ""]
    lines += [f"- {n}: {a:.2f} / {c:.2f}" for _, n, a, c in top]
    lines += ["", "Square-level decision tree:", "", "```", text.rstrip(), "```", ""]
    return lines


def square_main() -> None:
    neurons = pick_neurons()
    fens = discovery_fens() + heldout_fens()
    d = np.load(DISCOVERY)
    acts = square_acts(fens)
    rng = np.random.default_rng(0)
    lines = [EVIDENCE.read_text().rstrip(), "", "# Square level", ""]
    with Tablebase() as tb:
        for k, (layer, neuron) in enumerate(CHOSEN):
            j = neurons.index((layer, neuron))
            t = strong_threshold(d["peak"][:, j])
            desc = DESCRIPTIONS[(layer, neuron)]
            ctx = [i for i, f in enumerate(fens) if desc.holds(chess.Board(f), tb)]
            lines += [f"## L{layer}N{neuron} (square level)", ""]
            lines += square_section(layer, neuron, k, fens, acts, t, ctx, rng)
    EVIDENCE.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {EVIDENCE}")


if __name__ == "__main__":
    main()
    square_main()
