"""Shared tools for steering experiments: class-mean directions in the
residual stream, a forward pass that adds vectors, and tablebase move scores.

Directions are per token (square, from the side to move's view): for a layer
L and result class c, mu_c[L] is the mean of the residual stream (output of
layer L's second layer norm, what layer L+1 reads) over positions whose
tablebase result for the side to move is c. A steering vector from class a
to class b is mu_b - mu_a, shape (64, 768), added to every token.
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
import torch

from net import LeelaNet, _named_output
from policy import legal_policy
from tablebase import Result, Tablebase

CLASSES = [Result.WIN, Result.DRAW, Result.LOSS]


def point(layer: int) -> str:
    return f"encoder{layer}/ln2"


@torch.no_grad()
def class_means(net: LeelaNet, boards: list[chess.Board], labels: np.ndarray, layers: list[int],
                cache: Path | None = None) -> dict[int, np.ndarray]:
    """{layer: (3 classes, 64, 768)} means, classes in CLASSES order."""
    if cache is not None and cache.exists():
        d = np.load(cache)
        return {int(k.split("_")[1]): d[k] for k in d.files}
    sums = {L: np.zeros((3, 64, 768)) for L in layers}
    counts = np.zeros(3)
    for start in range(0, len(boards), 64):
        chunk = boards[start:start + 64]
        lab = labels[start:start + 64]
        with net._capture([point(L) for L in layers]) as store:
            net.model(net.inputs(chunk))
        for L in layers:
            x = store[point(L)].reshape(len(chunk), 64, 768).float().numpy()
            for k, c in enumerate(CLASSES):
                sums[L][k] += x[lab == int(c)].sum(0)
        for k, c in enumerate(CLASSES):
            counts[k] += (lab == int(c)).sum()
        print(f"means {start + len(chunk)}/{len(boards)}", end="\r", flush=True)
    means = {L: (sums[L] / np.maximum(counts, 1)[:, None, None]).astype(np.float32) for L in layers}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **{f"layer_{L}": m for L, m in means.items()})
    return means


@torch.no_grad()
def steered(net: LeelaNet, boards: list[chess.Board], layer: int | None, vecs: np.ndarray | None
            ) -> tuple[np.ndarray, np.ndarray]:
    """wdl (n, 3) and policy logits (n, 1858), with vecs (n, 64, 768) added to
    the residual stream after `layer` (None: no steering)."""
    n = len(boards)
    hooks = []
    if layer is not None and vecs is not None:
        add = torch.from_numpy(np.ascontiguousarray(vecs, dtype=np.float32))
        module = dict(net.model.named_modules())[point(layer)]

        def hook(_m, _i, out):
            return (out.reshape(n, 64, 768) + add.to(out.dtype)).reshape(out.shape)
        hooks.append(module.register_forward_hook(hook))
    try:
        out = net.model(net.inputs(boards))
    finally:
        for h in hooks:
            h.remove()
    return _named_output(out, "wdl").float().numpy(), _named_output(out, "policy").float().numpy()


def verdict(wdl: np.ndarray) -> np.ndarray:
    return np.array([int(CLASSES[i]) for i in wdl.argmax(-1)])


def top_move(board: chess.Board, logits: np.ndarray) -> chess.Move:
    pol = legal_policy(board, logits)
    return chess.Move.from_uci(max(pol, key=pol.get))


def move_quality(board: chess.Board, move: chess.Move, tb: Tablebase) -> dict:
    """How good a move is by the tablebase. 'best' = keeps the true result
    (win or draw); in a lost position, 'best' = among the moves that put off
    the loss longest by DTZ (the opponent's DTZ after the move is largest)."""
    truth = tb.result(board)
    res = tb.move_result(board, move)
    out = {"truth": int(truth), "result": int(res)}
    if truth != Result.LOSS:
        out["best"] = res == truth
        return out

    def opp_dtz(m: chess.Move) -> int:
        board.push(m)
        try:
            if board.is_checkmate():
                return 0
            return abs(tb.dtz(board))
        finally:
            board.pop()
    scores = {m: opp_dtz(m) for m in board.legal_moves if tb.move_result(board, m) == Result.LOSS}
    out["best"] = move in scores and scores[move] == max(scores.values())
    return out


def random_like(vecs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random directions with the same per-token norm as vecs."""
    r = rng.standard_normal(vecs.shape).astype(np.float32)
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    return r * np.linalg.norm(vecs, axis=-1, keepdims=True)
