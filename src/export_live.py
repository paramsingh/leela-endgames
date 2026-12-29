"""Export a steerable Leela for the browser ("Doomer Leela" live demo).

1. Take lc0's ONNX export of the net and add an input "steer" (float32
   [64, 768]) to the output of encoder9/ln2, the point steering.steered()
   hooks: the ln2 output is reshaped to (-1, 64, 768), steer is added (it
   broadcasts over the batch), and the result is reshaped back. The mlh
   output is dropped; wdl and policy are kept.
2. demo/live/dirs.bin: float32 [2, 64, 768]; row 0 = mu_loss - mu_win at
   layer 9 (results/steer_play/means.npz), row 1 = the seed-0 random
   direction, each square scaled to row 0's norm on that square (as in
   demo_games.py, so alpha x row 1 is exactly its r<alpha> control).
3. fp32, fp16 and int8 (dynamic quantization of the weights) versions,
   checked against PyTorch steered() on 2,000 positions at alpha 0, 2, 4,
   timed on CPU, and the smallest one with >= 99% argmax agreement at every
   alpha replays the 40 demo positions at alpha 4.
4. That model is committed in < 50 MB parts under demo/live/ with
   manifest.json and policy_map.json.

    uv run --group interp --with onnxruntime --with onnxconverter-common src/export_live.py
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import chess
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from net import ONNX, LeelaNet, encode
from policy import MOVES, legal_policy
from steer_play import MAX_PLIES, MEANS, K, defender_move
from steering import random_like, steered
from tablebase import Result, Tablebase

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "results" / "live"
LIVE = ROOT / "demo" / "live"
GAMES = ROOT / "demo" / "data" / "games.json"
POINT = "/encoder9/ln2"
IN, STEER, WDL, POL = "/input/planes", "steer", "/output/wdl", "/output/policy"
ALPHAS = [0.0, 2.0, 4.0]
N_CHECK = 2000
PART = 45 * 1024 * 1024


def build_fp32(path: Path) -> None:
    m = onnx.load(str(ONNX))
    g = m.graph
    (node,) = [n for n in g.node if n.name == POINT]
    raw = POINT + "/raw"
    node.output[0] = raw
    g.initializer.extend([numpy_helper.from_array(np.array([-1, 64, 768], dtype=np.int64), "steer/shape3")])
    g.node.extend([
        helper.make_node("Shape", [raw], ["steer/orig_shape"], name="steer/Shape"),
        helper.make_node("Reshape", [raw, "steer/shape3"], ["steer/r3"], name="steer/Reshape3"),
        helper.make_node("Add", ["steer/r3", STEER], ["steer/added"], name="steer/Add"),
        helper.make_node("Reshape", ["steer/added", "steer/orig_shape"], [POINT], name="steer/ReshapeBack"),
    ])
    g.input.append(helper.make_tensor_value_info(STEER, TensorProto.FLOAT, [64, 768]))
    keep = [o for o in g.output if o.name in (WDL, POL)]
    del g.output[:]
    g.output.extend(keep)
    # topological order: move the new nodes right after the ln2 node
    nodes = list(g.node)
    new = nodes[-4:]
    rest = nodes[:-4]
    i = [k for k, n in enumerate(rest) if n.name == POINT][0]
    del g.node[:]
    g.node.extend(rest[:i + 1] + new + rest[i + 1:])
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def build_fp16(src: Path, path: Path) -> None:
    from onnxconverter_common import float16
    m = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    onnx.save(m, str(path))


def build_int8(src: Path, path: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(path), weight_type=QuantType.QInt8)


def session(path: Path, threads: int = 4) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run(sess, boards, steer) -> tuple[np.ndarray, np.ndarray]:
    w, p = [], []
    for s in range(0, len(boards), 64):
        x = np.stack([encode(b) for b in boards[s:s + 64]])
        o = sess.run([WDL, POL], {IN: x, STEER: steer.astype(np.float32)})
        w.append(o[0])
        p.append(o[1])
    return np.concatenate(w), np.concatenate(p)


def argmax_moves(boards, pol) -> list[str]:
    out = []
    for b, lg in zip(boards, pol):
        lp = legal_policy(b, lg)
        out.append(max(lp, key=lp.get))
    return out


def check_positions(demo_fens) -> list[chess.Board]:
    pool = []
    for path in sorted((ROOT / "results" / "positions").glob("*.jsonl")):
        pool += [json.loads(line)["fen"] for line in path.open()]
    random.Random(0).shuffle(pool)
    fens = [f for f in pool if chess.Board(f).ep_square is None and not chess.Board(f).is_game_over()]
    return [chess.Board(f) for f in fens[:N_CHECK - len(demo_fens)] + demo_fens]


def play_ort(sess, tb, fen, steer) -> str:
    b = chess.Board(fen)
    strong = b.turn
    for _ in range(MAX_PLIES):
        if b.is_checkmate():
            return "mate"
        if b.is_stalemate():
            return "stalemate"
        if b.is_insufficient_material():
            return "rook lost"
        if b.is_repetition(3):
            return "repetition"
        if b.turn == strong:
            if tb.result(b) != Result.WIN:
                return "tablebase draw"
            _, pol = sess.run([WDL, POL], {IN: encode(b)[None], STEER: steer})
            lp = legal_policy(b, pol[0])
            m = chess.Move.from_uci(max(lp, key=lp.get))
        else:
            m = defender_move(b, tb)
        b.push(m)
    return ("mate" if b.is_checkmate() else "stalemate" if b.is_stalemate() else
            "rook lost" if b.is_insufficient_material() else "repetition" if b.is_repetition(3) else "won at cap")


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    LIVE.mkdir(parents=True, exist_ok=True)
    mu = np.load(MEANS)["layer_9"]
    loss_dir = (mu[K[-1]] - mu[K[1]]).astype(np.float32)
    rnd = random_like(loss_dir[None], np.random.default_rng(0))[0].astype(np.float32)
    dirs = np.stack([loss_dir, rnd]).astype(np.float32)
    (LIVE / "dirs.bin").write_bytes(dirs.tobytes())

    paths = {"fp32": WORK / "steer_fp32.onnx", "fp16": WORK / "steer_fp16.onnx", "int8": WORK / "steer_int8.onnx"}
    if not paths["fp32"].exists():
        build_fp32(paths["fp32"])
    if not paths["fp16"].exists():
        build_fp16(paths["fp32"], paths["fp16"])
    if not paths["int8"].exists():
        build_int8(paths["fp32"], paths["int8"])

    games = json.loads(GAMES.read_text())
    demo_fens = [p["fen"] for p in games["positions"]]
    boards = check_positions(demo_fens)
    net = LeelaNet()
    ref = {}
    for a in ALPHAS:
        w, p = [], []
        for s in range(0, len(boards), 64):
            chunk = boards[s:s + 64]
            vec = None if a == 0 else np.repeat((a * loss_dir)[None], len(chunk), 0)
            ww, pp = steered(net, chunk, 9 if a else None, vec)
            w.append(ww)
            p.append(pp)
        w, p = np.concatenate(w), np.concatenate(p)
        ref[a] = (w, argmax_moves(boards, p))
        print(f"pytorch alpha {a} done", flush=True)

    results = {}
    for name, path in paths.items():
        sess = session(path)
        r = {"bytes": path.stat().st_size}
        x1 = encode(boards[0])[None]
        z = np.zeros((64, 768), np.float32)
        for _ in range(3):
            sess.run([WDL, POL], {IN: x1, STEER: z})
        t0 = time.perf_counter()
        for b in boards[:100]:
            sess.run([WDL, POL], {IN: encode(b)[None], STEER: z})
        r["ms_per_position_batch1_4threads"] = (time.perf_counter() - t0) / 100 * 1000
        for a in ALPHAS:
            w, p = run(sess, boards, a * loss_dir)
            mv = argmax_moves(boards, p)
            r[f"a{a:g}"] = {"move_match": float(np.mean([x == y for x, y in zip(mv, ref[a][1])])),
                            "max_wdl_diff": float(np.abs(w - ref[a][0]).max())}
        results[name] = r
        print(name, json.dumps(r), flush=True)
        del sess

    ok = [n for n in ("int8", "fp16", "fp32") if all(results[n][f"a{a:g}"]["move_match"] >= 0.99 for a in ALPHAS)]
    pick = min(ok, key=lambda n: results[n]["bytes"])
    sess = session(paths[pick])
    with Tablebase() as tb:
        outs = [play_ort(sess, tb, f, (4.0 * loss_dir).astype(np.float32)) for f in demo_fens]
    replay = {k: outs.count(k) for k in sorted(set(outs))}
    agree = sum(o == p["runs"]["a4"]["outcome"] for o, p in zip(outs, games["positions"]))
    print("replay", pick, replay, "same outcome as demo_games", agree, flush=True)

    # parts
    for old in LIVE.glob("model.onnx.part*"):
        old.unlink()
    blob = paths[pick].read_bytes()
    parts = []
    for i in range(0, len(blob), PART):
        name = f"model.onnx.part{i // PART:02d}"
        (LIVE / name).write_bytes(blob[i:i + PART])
        parts.append({"file": name, "bytes": len(blob[i:i + PART])})
    m = onnx.load(str(paths[pick]), load_external_data=False)

    def io(v):
        return {"name": v.name, "dtype": TensorProto.DataType.Name(v.type.tensor_type.elem_type).lower(),
                "shape": [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]}
    manifest = {
        "model": f"lc0 768x15x24h-t82-swa-7464000, {pick}, steer input added at encoder9/ln2",
        "precision": pick, "parts": parts, "total_bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "opset": [{"domain": o.domain or "ai.onnx", "version": o.version} for o in m.opset_import],
        "op_types": sorted({n.op_type for n in m.graph.node}),
        "inputs": [io(v) for v in m.graph.input if v.name in (IN, STEER)],
        "outputs": [io(v) for v in m.graph.output],
        "steer": "added to the residual stream after encoder 9 (encoder9/ln2) on every square; pass alpha x a row of "
                 "dirs.bin (float32 [2, 64, 768]: row 0 = mu_loss - mu_win, row 1 = matched random, seed 0); zeros = "
                 "unsteered. Squares in the side-to-move frame, token = square index a1=0..h8=63 after the flip.",
        "outputs_meaning": {"/output/wdl": "probabilities [win, draw, loss] for the side to move",
                            "/output/policy": "1858 logits; see policy_map.json; softmax over legal moves only"},
        "input_encoding": (
            "planes [N,112,8,8] float32, lc0 INPUT_CLASSICAL_112_PLANE with no history (see src/net.py encode): "
            "board seen from the side to move (if Black is to move, flip ranks: square s -> s ^ 56, and 'our' = "
            "Black). Plane [p, rank, file]. Planes 0-5 our P N B R Q K, 6-11 their P N B R Q K, 12 repetition (0); "
            "this block of 13 is copied into all 8 history slots (planes 0-103). 104 our O-O-O right, 105 our "
            "O-O, 106 their O-O-O, 107 their O-O (all ones if the right exists). 108 all ones if Black to move. "
            "109 halfmove clock (raw count). 110 zeros. 111 all ones. En passant positions are not supported."),
        "check": {"vs_pytorch": results, "picked": pick, "replay_40_demo_alpha4": replay,
                  "replay_same_outcome_as_games_json": agree},
    }
    (LIVE / "manifest.json").write_text(json.dumps(manifest, indent=1))
    policy_map = {
        "moves": MOVES,
        "frame": "Each entry is a move in the side-to-move frame (as if White). If Black is to move, mirror "
                 "the ranks of the from- and to-square (rank r -> 9 - r, e.g. e7e5 -> e2e4) before looking up, and "
                 "mirror the found move back.",
        "promotions": "Indices 1792-1857 are promotions with a q/r/b suffix (for each 7th-rank file a..h, each "
                      "target file -1/0/+1, then q, r, b). A knight promotion uses the plain 4-character move "
                      "(e.g. a7a8), which is also the index for no promotion.",
        "castling": "UNVERIFIED: src/policy.py looks castling up as the king's two-square move (e1g1, e1c1) and "
                    "was checked against lc0 only on positions without castling rights. lc0 may index castling "
                    "as king-to-rook-square (e1h1, e1a1); check before relying on castling moves.",
        "probabilities": "Softmax of the logits over the legal moves only (policy temperature 1).",
    }
    (LIVE / "policy_map.json").write_text(json.dumps(policy_map))
    print("done", pick, len(parts), "parts")


if __name__ == "__main__":
    main()
