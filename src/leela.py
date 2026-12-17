"""Ask Leela's neural network for its raw opinion of a position.

lc0 normally runs a search (thousands of network calls) before answering.
We want the network's *instant* judgement, with no search, because that's
the thing we will later look inside. So we run lc0 with `go nodes 1`: it
evaluates the root position once and stops.

With `VerboseMoveStats` on, lc0 prints one line per legal move (that move's
policy probability P) and one "node" line for the root (the value head's
output: WL = win minus loss, D = draw probability).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

LC0 = os.environ.get("LC0", "lc0")
# Metal is the fast backend on Apple Silicon. Elsewhere we use the CPU backend
# (BLAS). Override with e.g. LC0_BACKEND=cuda.
DEFAULT_BACKEND = os.environ.get(
    "LC0_BACKEND", "metal" if sys.platform == "darwin" else "blas"
)

# One line per legal move, e.g.
#   info string e2e4  (322 ) N:  0 (+ 0) (P: 13.97%) ...
MOVE_LINE = re.compile(r"^info string (\S+)\s+\(\s*\d+\s*\).*?\(P:\s*([\d.]+)%\)")
# The root position, e.g.
#   info string node  (   6) N:  1 (+ 0) (P:  0.00%) (WL:  0.00005) (D: 1.000) ...
NODE_LINE = re.compile(r"^info string node .*?\(WL:\s*(-?[\d.]+)\).*?\(D:\s*([\d.]+)\)")


@dataclass
class LeelaEval:
    """Leela's raw opinion, from the point of view of the side to move."""

    win: float
    draw: float
    loss: float
    policy: dict[str, float]  # UCI move -> probability, sums to ~1
    best_move: str = ""  # the move lc0 would play (after search, if nodes > 1)

    @property
    def expected_score(self) -> float:
        """1 = certain win, 0.5 = draw, 0 = certain loss."""
        return self.win + 0.5 * self.draw

    @property
    def top_move(self) -> str:
        return max(self.policy, key=self.policy.get)


class Leela:
    def __init__(
        self, weights: Path | str, backend: str = DEFAULT_BACKEND, history_fill: str = "fen_only"
    ):
        self.proc = subprocess.Popen(
            [LC0, f"--weights={weights}", f"--backend={backend}"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        # Print per-move stats so we can read the raw policy and value.
        self._send("setoption name VerboseMoveStats value true")
        # lc0 flattens the policy with a temperature of ~1.36 by default to
        # help search explore. We want the network's actual output.
        self._send("setoption name PolicyTemperature value 1.0")
        # With search (nodes > 1), lc0 normally stops early once the best
        # move can't change ("smart pruning"). We want exactly `nodes` visits.
        self._send("setoption name SmartPruningFactor value 0")
        # The network sees the last 8 positions. A FEN has no history, so by
        # default ("fen_only") lc0 fills the gaps with copies of the current
        # position; "no" leaves those input planes empty.
        self._send(f"setoption name HistoryFill value {history_fill}")
        # We never set SyzygyPath, so lc0 can't peek at the tablebases.
        self._send("isready")
        self._read_until("readyok")

    def evaluate(self, fen: str, nodes: int = 1) -> LeelaEval:
        """nodes=1 is the raw network: one evaluation, no search. With more
        nodes lc0 searches, and the value it reports is the average over the
        positions it visited. The policy is always the network's raw prior.
        (Search option and best_move ported from PR #6.)
        """
        # Start from a clean slate every time. lc0 keeps its search tree (and
        # a cache of network outputs) between commands, and it treats two
        # positions with the same pieces but a different halfmove clock as
        # the same node: it would hand back the *old* evaluation, and
        # sometimes never stop searching. ucinewgame clears both.
        self._send("ucinewgame")
        self._send(f"position fen {fen}")
        self._send(f"go nodes {nodes}")
        policy: dict[str, float] = {}
        wl = d = None
        lines = self._read_until("bestmove")
        best_move = lines[-1].split()[1]
        for line in lines:
            if m := NODE_LINE.match(line):
                wl, d = float(m[1]), float(m[2])
            elif m := MOVE_LINE.match(line):
                policy[m[1]] = float(m[2]) / 100
        if wl is None:
            raise RuntimeError(f"lc0 gave no evaluation for {fen}")
        # WL = win - loss and win + draw + loss = 1, so:
        # (Clamped at 0 because lc0 rounds D to 3 decimals.)
        win = max(0.0, (1 - d + wl) / 2)
        loss = max(0.0, (1 - d - wl) / 2)
        return LeelaEval(win=win, draw=d, loss=loss, policy=policy, best_move=best_move)

    def close(self) -> None:
        self._send("quit")
        self.proc.wait(timeout=10)

    def __enter__(self) -> Leela:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _send(self, command: str) -> None:
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def _read_until(self, prefix: str) -> list[str]:
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("lc0 exited unexpectedly")
            line = line.rstrip("\n")
            lines.append(line)
            if line.startswith(prefix):
                return lines
