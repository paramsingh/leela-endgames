"""Leela's network in PyTorch, so we can read what happens inside it.

lc0 runs the network as a black box: position in, evaluation out. To read
neurons we need the activations in between. So we:

  1. convert the weights to ONNX with lc0 itself (`lc0 leela2onnx`),
  2. turn the ONNX graph into a PyTorch module with onnx2torch,
  3. build the 112 input planes ourselves (`encode`), and
  4. attach forward hooks to the modules we want to read.

Step 3 is where bugs hide, so `check_against_lc0.py` compares this module's
value output with lc0's on real positions.

Shapes. The network is a transformer whose 64 tokens are the squares, seen
from the side to move: token 0 is a1 for White to move, but a8 for Black to
move (lc0 flips the board vertically so "our" pieces always start at the
bottom). `token_square` converts. Each of the 15 encoder layers has an MLP
that maps a square's 768 numbers to 1,024 hidden units ("neurons"), applies
the Mish nonlinearity, and maps back to 768. `mlp_activations` returns those
hidden units after Mish: one value per neuron per square.
"""

from __future__ import annotations

import contextlib
import subprocess
from pathlib import Path

import chess
import numpy as np
import onnx
import onnx2torch
import torch

ROOT = Path(__file__).resolve().parent.parent
PB = ROOT / "data" / "nets" / "768x15x24h-t82-swa-7464000.pb.gz"
ONNX = ROOT / "data" / "onnx" / "768x15x24h-t82-swa-7464000.onnx"

N_LAYERS = 15
D_MLP = 1024

PIECE_ORDER = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def convert_to_onnx(pb: Path = PB, out: Path = ONNX) -> Path:
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["lc0", "leela2onnx", f"--input={pb}", f"--output={out}"],
                       check=True, capture_output=True)
    return out


def token_square(token: int, white_to_move: bool) -> int:
    """Board square (python-chess numbering, a1 = 0) that a token stands for."""
    return token if white_to_move else chess.square_mirror(token)


def square_token(square: int, white_to_move: bool) -> int:
    return token_square(square, white_to_move)  # mirroring is its own inverse


def encode(board: chess.Board) -> np.ndarray:
    """The 112 input planes for a position given as a FEN (no move history).

    Follows lc0's encoder.cc for this net's format, INPUT_CLASSICAL_112_PLANE,
    with lc0's default HistoryFill=fen_only:

      planes 0-103   8 history slots x 13 planes: our P N B R Q K, their
                     P N B R Q K, "has repeated". With no history, lc0 copies
                     the current position into all 8 slots.
      planes 104-107 castling rights (all ones if the right exists)
      plane 108      all ones if Black is to move
      plane 109      halfmove clock, raw ply count (not divided by 100)
      plane 110      zeros (used to be the move counter)
      plane 111      all ones (helps the network find the board edge)

    Everything is seen from the side to move: "our" pieces, and the board
    flipped vertically when Black is to move.
    """
    planes = np.zeros((112, 8, 8), dtype=np.float32)
    us = board.turn
    current = np.zeros((13, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        sq = square if us == chess.WHITE else chess.square_mirror(square)
        offset = 0 if piece.color == us else 6
        current[offset + PIECE_ORDER.index(piece.piece_type), sq // 8, sq % 8] = 1
    for slot in range(8):
        planes[slot * 13:(slot + 1) * 13] = current

    them = not us
    planes[104] = board.has_queenside_castling_rights(us)
    planes[105] = board.has_kingside_castling_rights(us)
    planes[106] = board.has_queenside_castling_rights(them)
    planes[107] = board.has_kingside_castling_rights(them)
    planes[108] = us == chess.BLACK
    planes[109] = board.halfmove_clock
    planes[111] = 1
    if board.ep_square is not None:
        raise ValueError("en passant positions need the previous move; not supported")
    return planes


class LeelaNet:
    def __init__(self, onnx_path: Path | None = None, device: str = "cpu"):
        path = onnx_path or convert_to_onnx()
        self.model = onnx2torch.convert(onnx.load(str(path))).to(device).eval()
        self.device = device

    def inputs(self, boards: list[chess.Board]) -> torch.Tensor:
        return torch.from_numpy(np.stack([encode(b) for b in boards])).to(self.device)

    @torch.no_grad()
    def wdl(
        self, boards: list[chess.Board], ablate: dict[tuple[int, int], np.ndarray | float] | None = None
    ) -> np.ndarray:
        """(n, 3) win/draw/loss probabilities for the side to move."""
        with self._ablate(ablate or {}, len(boards)):
            out = self.model(self.inputs(boards))
        return _named_output(out, "wdl").float().cpu().numpy()

    @torch.no_grad()
    def policy(self, boards: list[chess.Board]) -> np.ndarray:
        """(n, 1858) raw policy logits; decode with policy.legal_policy."""
        out = self.model(self.inputs(boards))
        return _named_output(out, "policy").float().cpu().numpy()

    @contextlib.contextmanager
    def _capture(self, names: list[str]):
        store: dict[str, torch.Tensor] = {}
        modules = dict(self.model.named_modules())
        hooks = [
            modules[n].register_forward_hook(
                lambda _m, _i, out, n=n: store.__setitem__(n, out.detach())
            )
            for n in names
        ]
        try:
            yield store
        finally:
            for h in hooks:
                h.remove()

    @contextlib.contextmanager
    def _ablate(self, ablations: dict[tuple[int, int], np.ndarray | float], n: int):
        """Overwrite MLP neurons during the forward pass.

        ablations maps (layer, neuron) to the value to write: a number (e.g.
        0.0 for zero-ablation) or an array of 64 values, one per token (e.g.
        the neuron's mean activation on each square, for mean-ablation).
        """
        modules = dict(self.model.named_modules())
        by_layer: dict[int, list[tuple[int, torch.Tensor]]] = {}
        for (layer, neuron), value in ablations.items():
            v = torch.as_tensor(np.broadcast_to(np.asarray(value, dtype=np.float32), (64,)).copy(),
                                device=self.device)
            by_layer.setdefault(layer, []).append((neuron, v))

        def make_hook(edits):
            def hook(_m, _i, out):
                view = out.reshape(n, 64, D_MLP).clone()
                for neuron, v in edits:
                    view[:, :, neuron] = v.to(view.dtype)
                return view.reshape(out.shape)
            return hook

        hooks = [modules[f"encoder{layer}/ffn/dense1/mish"].register_forward_hook(make_hook(edits))
                 for layer, edits in by_layer.items()]
        try:
            yield
        finally:
            for h in hooks:
                h.remove()

    @torch.no_grad()
    def mlp_activations(
        self,
        boards: list[chess.Board],
        layers: list[int] | None = None,
        ablate: dict[tuple[int, int], np.ndarray | float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """MLP hidden units after Mish, and the value output.

        Returns (acts, wdl): acts has shape (n, len(layers), 64, 1024), indexed
        by token (see `token_square`); wdl has shape (n, 3). With `ablate`
        (see `_ablate`), those neurons are overwritten first, so later layers
        and the output see the edited values.
        """
        layers = list(range(N_LAYERS)) if layers is None else layers
        names = [f"encoder{layer}/ffn/dense1/mish" for layer in layers]
        n = len(boards)
        with self._ablate(ablate or {}, n), self._capture(names) as store:
            out = self.model(self.inputs(boards))
        acts = (np.stack([store[name].reshape(n, 64, D_MLP).float().cpu().numpy() for name in names],
                         axis=1) if names else np.zeros((n, 0, 64, D_MLP), dtype=np.float32))
        return acts, _named_output(out, "wdl").float().cpu().numpy()


def _named_output(out, name: str) -> torch.Tensor:
    """onnx2torch returns the graph outputs in order: wdl, policy, mlh for lc0
    nets. Pick by shape so we don't depend on that order."""
    outs = out if isinstance(out, (list, tuple)) else [out]
    if name == "wdl":
        (t,) = [o for o in outs if o.shape[-1] == 3]
        return t
    if name == "policy":
        (t,) = [o for o in outs if o.shape[-1] == 1858]
        return t
    raise KeyError(name)
