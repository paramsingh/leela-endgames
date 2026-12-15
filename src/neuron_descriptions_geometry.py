"""Second-try descriptions for 5 neurons, this time with geometry.

PR #10's descriptions for these neurons named a context the neuron needs, but
fired in only 6-48% of the positions they picked out. Here each one is
rewritten from what geometry_evidence.py (and probing on the same positions)
shows about *when* the neuron fires inside that context: which squares, which
pieces, how far from which king.

Written from PR #10's discovery and held-out positions (pool [0, 6000)),
which now both count as discovery. They were committed before anything
computed an activation on the new test positions, pool [6000, 9000). The
pass rules are PR #10's, unchanged (neuron_descriptions.py): recall >= 80%,
precision >= 50%, and the edit test.

For each, the comment gives recall / precision on the 6,000 positions it was
written from. That's in-sample: expect the test numbers to be lower.

Some of these lean on material and the result as much as on geometry. Where
the geometry didn't help, the comment says so: that's part of the finding.
"""

from __future__ import annotations

import chess

from neuron_descriptions import B, Bi, Description, P, Q, R, W, count, has, material, result, squares
from tablebase import Result


def rank_seen(sq: int, b: chess.Board) -> int:
    """Rank as the side to move sees it: 0 = our back rank, 7 = theirs."""
    r = chess.square_rank(sq)
    return r if b.turn == chess.WHITE else 7 - r


def edge_file(sq: int) -> bool:
    return chess.square_file(sq) in (0, 7)


def ahead(b: chess.Board) -> int:
    """Our material minus theirs."""
    return material(b, b.turn) - material(b, not b.turn)


def kings_apart(b: chess.Board) -> int:
    return chess.square_distance(b.king(chess.WHITE), b.king(chess.BLACK))


def far_bishops(b: chess.Board) -> set[int]:
    return {sq for sq in squares(b, None, Bi) if rank_seen(sq, b) >= 4 or edge_file(sq)}


def white_pawn(b: chess.Board) -> int:
    return next(iter(b.pieces(P, W)))


def their_heavy_reach(b: chess.Board) -> set[int]:
    """Empty squares the opponent's rook or queen attacks, 3+ squares from their king."""
    opp = not b.turn
    return {sq for sq in chess.SQUARES if b.piece_at(sq) is None
            and chess.square_distance(sq, b.king(opp)) >= 3
            and any(b.piece_type_at(a) in (R, Q) for a in b.attackers(opp, sq))}


def our_rook_reach_near_their_king(b: chess.Board) -> set[int]:
    """Squares our rook attacks, 2 to 5 squares from their king."""
    tk = b.king(not b.turn)
    return {sq for sq in chess.SQUARES if 2 <= chess.square_distance(sq, tk) <= 5
            and any(b.piece_type_at(a) == R for a in b.attackers(b.turn, sq))}


GEOMETRY: dict[tuple[int, int], Description] = {
    # In-sample: old 99% / 49%, new 90% / 64%. Geometry helped: bishops on our
    # own half, away from the a- and h-files, rarely make it fire.
    (0, 403): Description(
        "A bishop (either side's) stands on the opponent's half of the board, as the side to move "
        "sees it, or on the a- or h-file; it peaks on that bishop.",
        lambda b, tb: bool(far_bishops(b)),
        site=far_bishops),
    # In-sample: old 99% / 22%, new 83% / 48%. Mostly material: one pawn and a
    # moderate lead. The geometry (pawn not yet past the 5th rank) added a little.
    (3, 824): Description(
        "Black is to move; White has exactly one pawn and is 1 to 8 points of material ahead; and "
        "either the pawn hasn't gone past the 5th rank or Black has a piece (not only pawns). It "
        "peaks on that pawn.",
        lambda b, tb: (b.turn == B and count(b, W, P) == 1 and 1 <= material(b, W) - material(b, B) <= 8
                       and (chess.square_rank(white_pawn(b)) <= 4 or material(b, B) - count(b, B, P) >= 3)),
        site=lambda b: squares(b, W, P)),
    # In-sample: old 82% / 35%, new 89% / 51%. Geometry gave the site, not the
    # precision: per square it fires where the opponent's rook or queen
    # reaches, away from their own king, but nearly every position with a rook
    # has such squares. The gain came from adding queens with a major piece on
    # our side and dropping Black-to-move wins.
    (7, 538): Description(
        "The opponent has a rook, or a queen while we have a queen or rook; and it isn't Black to "
        "move and winning. It peaks on an empty square the opponent's rook or queen attacks, at "
        "least 3 squares from their own king.",
        lambda b, tb: ((has(b, not b.turn, R) or (has(b, not b.turn, Q) and has(b, b.turn, Q, R)))
                       and not (b.turn == B and result(b, tb) == Result.WIN)),
        site=their_heavy_reach, about_result=True),
    # In-sample: old 98% / 6%, new 84% / 16%. Geometry didn't help: king
    # placement barely separates. It fires in a patchwork of signatures (KBN
    # mates, KNN, rook vs queen) that no geometric rule covered; the best
    # recall-keeping rule is a material band.
    (14, 492): Description(
        "The side to move doesn't win, and is 3 to 6 points of material behind or exactly 3 ahead; "
        "it peaks on or next to the opponent's king.",
        lambda b, tb: (result(b, tb) != Result.WIN and (-6 <= ahead(b) <= -3 or ahead(b) == 3)),
        site=lambda b: {sq for sq in chess.SQUARES
                        if chess.square_distance(sq, b.king(not b.turn)) <= 1}, about_result=True),
    # In-sample: old 87% / 13%, new 63% / 16%. Geometry didn't help: rook
    # placement (cutting the king off, checking, distance) doesn't separate.
    # Kings far apart was the only lead, and it costs recall.
    (14, 1021): Description(
        "We have a rook, the opponent has none, and the kings are at least 4 squares apart; it peaks "
        "on a square our rook attacks, 2 to 5 squares from their king.",
        lambda b, tb: has(b, b.turn, R) and not has(b, not b.turn, R) and kings_apart(b) >= 4,
        site=our_rook_reach_near_their_king),
}
