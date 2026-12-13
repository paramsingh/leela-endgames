"""Step 2, part 3: does the network *use* L4N859?

Step 2 showed that L4N859 carries "can the defending king catch the pawn?".
Carrying information isn't the same as using it. So we switch the neuron off
and watch the value head:

  zero-ablation  set the neuron to 0 on every square
  mean-ablation  set it to its average activation on each square (over the
                 sampled positions), a gentler edit that keeps the neuron at
                 a value the network is used to seeing

and compare the win/draw/loss verdict with the tablebase before and after,
broken down by side to move and by race margin.

Control: random layer-4 neurons with similar activity levels, ablated the same
way. If L4N859 only does as much damage as a random neuron, the effect is
generic, not about the concept.

Compensation: if the output barely moves, did later layers make up for the
loss, or did the information never matter? We track, in every later layer,
the neuron that tracks "draw" best, with and without the ablation.

    uv run --group interp src/ablate_kpvk.py
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

from net import D_MLP, N_LAYERS, LeelaNet
from neurons_kpvk import CACHE as ACTS_CACHE
from neurons_kpvk import correlations

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "ablation_kpvk.md"
OUT = ROOT / "results" / "ablation_kpvk"

LAYER, NEURON = 4, 859
N_CONTROLS = 10
CONTROL_POSITIONS = 2000
BATCH = 256


def race_margin(board: chess.Board) -> int:
    """Rule-of-the-square margin from the defender's side, tempo included:
    >= 0 means the black king catches the pawn in a pure race."""
    (p,) = board.pieces(chess.PAWN, chess.WHITE)
    r = chess.square_rank(p)
    pawn_moves = 7 - r - (1 if r == 1 else 0)
    queening = chess.square(chess.square_file(p), 7)
    tempo = 0 if board.turn == chess.BLACK else 1
    return pawn_moves - tempo - chess.square_distance(board.king(chess.BLACK), queening)


def run(net: LeelaNet, boards, ablate=None, track=None):
    """WDL for every board, plus the peak activation of tracked (layer, neuron)s."""
    wdl, tracked = [], []
    layers = sorted({layer for layer, _ in track}) if track else []
    for i in range(0, len(boards), BATCH):
        chunk = boards[i:i + BATCH]
        if track:
            acts, w = net.mlp_activations(chunk, layers, ablate=ablate)
            tracked.append(np.stack([acts[:, layers.index(l), :, n].max(axis=1) for l, n in track],
                                    axis=1))
        else:
            w = net.wdl(chunk, ablate=ablate)
        wdl.append(w)
    return np.concatenate(wdl), (np.concatenate(tracked) if track else None)


def token_means(net: LeelaNet, boards) -> np.ndarray:
    """(64, 1024) mean layer-4 activation per token, over `boards`."""
    total = np.zeros((64, D_MLP))
    for i in range(0, len(boards), BATCH):
        acts, _ = net.mlp_activations(boards[i:i + BATCH], [LAYER])
        total += acts[:, 0].sum(axis=0)
    return (total / len(boards)).astype(np.float32)


def summarise(wdl: np.ndarray, truth: np.ndarray) -> dict:
    verdict = np.array([[1, 0, -1][k] for k in wdl.argmax(axis=1)])
    return {"verdict": verdict, "correct": verdict == truth,
            "score": wdl[:, 0] + 0.5 * wdl[:, 1], "draw": wdl[:, 1]}


def main() -> None:
    data = dict(np.load(ACTS_CACHE))
    fens = [str(f) for f in data["fens"]]
    boards = [chess.Board(f) for f in fens]
    truth = data["wdl"].astype(int)
    btm = np.array([b.turn == chess.BLACK for b in boards])
    margin = np.array([race_margin(b) for b in boards])
    active = data["peak"][:, LAYER, NEURON].astype(np.float32) > 2.0
    net = LeelaNet()

    # Each stage is saved to results/ablation_kpvk/ as it finishes, so an
    # interrupted run picks up where it stopped.
    OUT.mkdir(parents=True, exist_ok=True)

    def stage(name, compute):
        path = OUT / f"{name}.npz"
        if not path.exists():
            print(name, flush=True)
            np.savez_compressed(path, **compute())
        return dict(np.load(path))

    saved: dict = {}
    saved["means"] = stage("means", lambda: {"means": token_means(net, boards)})["means"]
    means = saved["means"]

    # Later layers: the neuron in each that tracks "draw" best (Black to move).
    corr = correlations(data["peak"][btm], (truth[btm] == 0).astype(np.float32))
    track = [(layer, int(np.abs(corr[layer]).argmax())) for layer in range(LAYER + 1, N_LAYERS)]
    saved["track"] = np.array(track)

    def with_track(ablate):
        w, t = run(net, boards, ablate, track)
        return {"wdl": w, "tracked": t}

    b = stage("base", lambda: with_track(None))
    saved["base"], saved["base_tracked"] = b["wdl"], b["tracked"]
    z = stage("zero", lambda: with_track({(LAYER, NEURON): 0.0}))
    saved["zero"], saved["zero_tracked"] = z["wdl"], z["tracked"]
    saved["mean"] = stage("mean", lambda: {"wdl": run(net, boards, {(LAYER, NEURON): means[:, NEURON]})[0]})["wdl"]

    # Controls: random layer-4 neurons whose activity on these positions is
    # within a factor of 2 of L4N859's, on a fixed subset of positions.
    level = data["peak"][:, LAYER].astype(np.float32).mean(axis=0)
    pool = [n for n in range(D_MLP)
            if n != NEURON and 0.5 * level[NEURON] <= level[n] <= 2 * level[NEURON]]
    rng = np.random.default_rng(0)
    controls = sorted(rng.choice(pool, N_CONTROLS, replace=False).tolist())
    subset = np.sort(rng.choice(len(boards), CONTROL_POSITIONS, replace=False))
    saved["controls"], saved["subset"] = np.array(controls), subset
    sub = [boards[i] for i in subset]
    for kind in ("zero", "mean"):
        res = []
        for n in [NEURON] + controls:  # row 0 is L4N859 on the same subset
            value = 0.0 if kind == "zero" else means[:, n]
            res.append(stage(f"ctrl_{kind}_{n}",
                             lambda v=value, n=n: {"wdl": run(net, sub, {(LAYER, n): v})[0]})["wdl"])
        saved[f"ctrl_{kind}"] = np.stack(res)

    base = summarise(saved["base"], truth)
    lines = [
        f"# Ablating L{LAYER}N{NEURON} in KPvK",
        "",
        f"{len(boards)} KPvK positions from `neurons_kpvk.py`. The neuron is overwritten on all 64 "
        "squares; everything downstream sees the edited value. Verdict = Leela's most likely "
        "outcome; \"correct\" = matches the tablebase. Generated by "
        "`uv run --group interp src/ablate_kpvk.py`.",
        "",
        "## Effect on the value head",
        "",
        "| condition | positions | accuracy | verdicts changed | broken (right → wrong) "
        "| fixed (wrong → right) | mean \\|Δ expected score\\| | mean Δ P(draw) |",
        "|---|--:|--:|--:|--:|--:|--:|--:|",
    ]

    def row(name, wdl, mask):
        s = summarise(wdl, truth)
        b = {k: v[mask] for k, v in base.items()}
        s = {k: v[mask] for k, v in s.items()}
        changed = (s["verdict"] != b["verdict"]).sum()
        broken = (b["correct"] & ~s["correct"]).sum()
        fixed = (~b["correct"] & s["correct"]).sum()
        return (f"| {name} | {mask.sum()} | {s['correct'].mean():.2%} | {changed} | {broken} | {fixed} "
                f"| {np.abs(s['score'] - b['score']).mean():.5f} "
                f"| {(s['draw'] - b['draw']).mean():+.5f} |")

    everything = np.ones(len(boards), dtype=bool)
    for mask_name, mask in [("all", everything), ("Black to move", btm), ("White to move", ~btm),
                            ("Black to move, neuron active (peak > 2)", btm & active)]:
        lines.append(f"| baseline, {mask_name} | {mask.sum()} | {base['correct'][mask].mean():.2%} "
                     "| - | - | - | - | - |")
        lines.append(row(f"zero, {mask_name}", saved["zero"], mask))
        lines.append(row(f"mean, {mask_name}", saved["mean"], mask))

    lines += ["", "## By race margin (zero-ablation)", "",
              "Margin ≥ 0: the black king catches the pawn in a pure race (tempo included). "
              "Δ is ablated minus baseline, from the side to move's point of view.", "",
              "| side to move | margin | n | draw rate (tablebase) | mean P(draw) before | mean Δ P(draw) "
              "| max \\|Δ P(draw)\\| | verdicts changed |",
              "|---|--:|--:|--:|--:|--:|--:|--:|"]
    z = saved["zero"]
    for side, smask in (("Black", btm), ("White", ~btm)):
        for m in range(-4, 4):
            mask = smask & (margin == m)
            if mask.sum() < 20:
                continue
            d = z[mask, 1] - saved["base"][mask, 1]
            changed = (z[mask].argmax(1) != saved["base"][mask].argmax(1)).sum()
            lines.append(f"| {side} | {m:+d} | {mask.sum()} | {(truth[mask] == 0).mean():.0%} "
                         f"| {saved['base'][mask, 1].mean():.3f} | {d.mean():+.5f} "
                         f"| {np.abs(d).max():.4f} | {changed} |")

    # Controls.
    sub = saved["subset"]
    def effect(w):
        b = saved["base"][sub]
        return (np.abs((w[:, 0] + 0.5 * w[:, 1]) - (b[:, 0] + 0.5 * b[:, 1])).mean(),
                int((w.argmax(1) != b.argmax(1)).sum()))
    lines += ["", "## Control: random layer-4 neurons", "",
              f"The same ablations on {len(sub)} positions, for L{LAYER}N{NEURON} and "
              f"{len(saved['controls'])} random layer-4 neurons whose activity on these positions is "
              "within a factor of 2 of its own.", "",
              "| neuron | zero: mean \\|Δ score\\| | zero: verdicts changed | mean: mean \\|Δ score\\| "
              "| mean: verdicts changed |", "|---|--:|--:|--:|--:|"]
    names = [f"**L{LAYER}N{NEURON}**"] + [f"L{LAYER}N{n}" for n in saved["controls"]]
    zero_effects = []
    for i, name in enumerate(names):
        ez, cz = effect(saved["ctrl_zero"][i])
        em, cm = effect(saved["ctrl_mean"][i])
        zero_effects.append(ez)
        lines.append(f"| {name} | {ez:.5f} | {cz} | {em:.5f} | {cm} |")
    rank = 1 + sum(e > zero_effects[0] for e in zero_effects[1:])
    lines += ["", f"Under zero-ablation, L{LAYER}N{NEURON} ranks {rank} of {len(names)} by mean "
              "|Δ expected score|.", ""]

    # Compensation.
    track = [tuple(t) for t in saved["track"]]
    mask = btm & active
    bt, zt = saved["base_tracked"][mask], saved["zero_tracked"][mask]
    sd = saved["base_tracked"][btm].std(axis=0) + 1e-6
    lines += ["## Do later layers notice?", "",
              f"For each later layer, the neuron whose peak activation tracks \"draw\" best "
              "(Black to move). Change when L4N859 is zeroed, on the Black-to-move positions where "
              f"L4N859 is active (n = {mask.sum()}), in units of that neuron's spread across "
              "positions (standard deviations).", "",
              "| layer | neuron | corr with draw | mean change (SD) | largest change (SD) |",
              "|--:|---|--:|--:|--:|"]
    corr = correlations(data["peak"][btm], (truth[btm] == 0).astype(np.float32))
    for j, (layer, n) in enumerate(track):
        change = (zt[:, j] - bt[:, j]) / sd[j]
        lines.append(f"| {layer} | N{n} | {corr[layer, n]:+.2f} | {change.mean():+.3f} "
                     f"| {np.abs(change).max():.3f} |")

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
