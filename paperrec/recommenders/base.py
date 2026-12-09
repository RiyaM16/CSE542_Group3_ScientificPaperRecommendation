from __future__ import annotations

from typing import List

import numpy as np

from ..protocol import Query, Snapshot


class Recommender:
    name = "base"

    def __init__(self, snap: Snapshot):
        self.snap = snap

    def recommend(self, queries: List[Query], k_seeds: int, topn: int = 100) -> np.ndarray:
        """Return int array (len(queries), topn) of pool row indices, best first,
        seeds excluded.  Pads with -1 if fewer than topn candidates exist."""
        raise NotImplementedError


def topn_from_scores(scores: np.ndarray, queries: List[Query], k_seeds: int, topn: int) -> np.ndarray:
    """scores: (Q, m) dense.  Mask seeds, take top-n."""
    scores = scores.copy()
    for r, q in enumerate(queries):
        for s in q.seeds(k_seeds):
            scores[r, s] = -np.inf
    topn = min(topn, scores.shape[1])
    part = np.argpartition(-scores, topn - 1, axis=1)[:, :topn]
    ps = np.take_along_axis(scores, part, 1)
    order = np.argsort(-ps, axis=1, kind="stable")
    return np.take_along_axis(part, order, 1)


def topn_from_shared_scores(scores: np.ndarray, queries: List[Query], k_seeds: int, topn: int) -> np.ndarray:
    """Rank one shared score vector per query without tiling it into a Q x m matrix."""
    order = np.argsort(-scores, kind="stable")
    out = np.full((len(queries), topn), -1, dtype=np.int64)
    for row, query in enumerate(queries):
        excluded = set(query.seeds(k_seeds))
        selected = [int(i) for i in order[:topn + len(excluded)] if int(i) not in excluded][:topn]
        out[row, :len(selected)] = selected
    return out


def chunks(seq, size):
    for i in range(0, len(seq), size):
        yield i, seq[i:i + size]
