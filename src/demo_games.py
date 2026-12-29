"""Precompute the games for the "Doomer Leela" demo page (data only).

Matches PR 21's setup on new positions: fresh won KRvK positions
(sample_cohort("KRvK", 4000, seed=31); strong side to move, tablebase win,
not cursed, value head says "win" unsteered, not in any PR 16/20/21 set),
the FIRST 40 that qualify. Push alpha x (mu_loss - mu_win) at layer 9 on every
square (results/steer_play/means.npz), alpha in {0, 0.5, ..., 4}. Control per
nonzero alpha: one random direction (seed 0), each square scaled to that
square's norm in the loss push. Play as steer_loss.play: Leela plays the
steered policy's argmax, the defender plays tablebase-best, 60 plies.

Each Leela ply also records the steered value head (win/draw/loss from
Leela's side, before the move) and the steered policy's top 3 moves
(softmax over legal moves). "tb" on every ply is the strong side's
tablebase result after the move.

    uv run --group interp src/demo_games.py   # writes demo/data/games.json
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from net import PB, LeelaNet
from policy import legal_policy
from sampling import sample_cohort
from steer_play import MAX_PLIES, MEANS, STATE, K, defender_move
from steering import class_means, random_like, steered, verdict
from tablebase import Result, Tablebase

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo" / "data" / "games.json"
LAYER = 9
ALPHAS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
N = 40
NAMES = {1: "win", 0: "draw", -1: "loss"}


def r3(x: float) -> float:
    return round(float(x), 3)


def strong_result(b: chess.Board, strong: bool, tb: Tablebase) -> str:
    if b.is_checkmate():
        return "win" if b.turn != strong else "loss"
    if b.is_stalemate() or b.is_insufficient_material():
        return "draw"
    r = int(tb.result(b))
    return NAMES[r if b.turn == strong else -r]


def excluded() -> set[str]:
    used = {f for fs in json.loads(STATE.read_text())["sets"].values() for f in fs}
    confirm = ROOT / "results" / "steer_loss_confirm.json"
    used |= set(json.loads(confirm.read_text())["fens"])
    return used


def positions(net, tb) -> list[str]:
    used = excluded()
    cand = []
    for b in sample_cohort("KRvK", 4000, seed=31):
        f = b.fen()
        if f in used or tb.wdl(b) in (1, -1) or tb.result(b) != Result.WIN:
            continue
        cand.append(f)
    wdl, _ = steered(net, [chess.Board(f) for f in cand], None, None)
    return [f for f, v in zip(cand, verdict(wdl)) if v == 1][:N]


def play(net, tb, fen, vec) -> dict:
    b = chess.Board(fen)
    strong = b.turn
    plies = []
    outcome = None
    for _ in range(MAX_PLIES):
        if b.is_checkmate():
            outcome = "mate"
        elif b.is_stalemate():
            outcome = "stalemate"
        elif b.is_insufficient_material():
            outcome = "rook lost"
        elif b.is_repetition(3):
            outcome = "repetition"
        elif b.turn == strong and tb.result(b) != Result.WIN:
            outcome = "tablebase draw"
        if outcome:
            break
        if b.turn == strong:
            wdl, pol = steered(net, [b], LAYER if vec is not None else None, None if vec is None else vec[None])
            p = legal_policy(b, pol[0])
            top = sorted(p.items(), key=lambda kv: -kv[1])[:3]
            m = chess.Move.from_uci(top[0][0])
            ply = {"uci": m.uci(), "by": "L", "wdl": [r3(x) for x in wdl[0]], "top": [[u, r3(q)] for u, q in top]}
        else:
            m = defender_move(b, tb)
            ply = {"uci": m.uci(), "by": "D"}
        b.push(m)
        ply["tb"] = strong_result(b, strong, tb)
        plies.append(ply)
    if outcome is None:
        outcome = ("mate" if b.is_checkmate() else "stalemate" if b.is_stalemate() else
                   "rook lost" if b.is_insufficient_material() else "repetition" if b.is_repetition(3) else
                   "won at cap")
    return {"outcome": outcome, "plies": plies}


def main() -> None:
    net = LeelaNet()
    means = class_means(net, [], np.array([]), [LAYER], MEANS)[LAYER]
    loss_dir = means[K[-1]] - means[K[1]]
    runs = [(f"a{a:g}", a * loss_dir if a else None) for a in ALPHAS]
    runs += [(f"r{a:g}", random_like((a * loss_dir)[None], np.random.default_rng(0))[0]) for a in ALPHAS if a]
    with Tablebase() as tb:
        fens = positions(net, tb)
        out = []
        for i, f in enumerate(fens):
            games = {k: play(net, tb, f, v) for k, v in runs}
            out.append({"fen": f, "dtz": int(abs(tb.dtz(chess.Board(f)))), "runs": games})
            print(f"{i + 1}/{len(fens)}", flush=True)
    summary = {k: dict(Counter(p["runs"][k]["outcome"] for p in out)) for k, _ in runs}
    data = {"meta": {"net": PB.name.removesuffix(".pb.gz"), "layer": LAYER, "direction": "mu_loss - mu_win",
                     "alphas": ALPHAS, "random_seed": 0, "max_plies": MAX_PLIES, "n_positions": len(out),
                     "summary": summary},
            "positions": out}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
