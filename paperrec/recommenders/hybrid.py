"""Two-stage hybrid recommender: dense retrieval + graph expansion -> feature reranking.

Three stage-2 scorers are provided so they can be compared at scale:
    linear : weighted sum of z-scored features, weights tuned directly for NDCG@10
    lr     : logistic regression (pointwise learning-to-rank) on the same features
    rrf    : reciprocal-rank fusion of sem / ppr / pr rankings (no training)
"""
from __future__ import annotations

from typing import List

import numpy as np

from ..features import FEATURES, CandidateSet, build_candidates
from ..metrics import _disc
from ..protocol import Query, Snapshot
from .base import Recommender


# ---------------------------------------------------------------------------
def fast_ndcg10(scores: np.ndarray, cs: CandidateSet, k: int = 10) -> np.ndarray:
    """NDCG@k from candidate-set scores (vectorised; used inside the tuner)."""
    s = np.where(cs.valid, scores, -np.inf)
    kk = min(k, s.shape[1])
    top = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
    ts = np.take_along_axis(s, top, 1)
    order = np.argsort(-ts, axis=1, kind="stable")
    top = np.take_along_axis(top, order, 1)
    rel = np.take_along_axis(cs.labels, top, 1)
    d = _disc(kk)
    dcg = (rel * d).sum(1)
    ideal = np.minimum(cs.n_targets, kk)
    idcg = np.array([d[:h].sum() for h in ideal])
    return np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)


def tune_weights(cs: CandidateSet, mask: np.ndarray, seed=0, n_random=300, passes=3) -> tuple[np.ndarray, float]:
    """Random search + coordinate ascent on mean NDCG@10 (validation queries).
    `mask[f]` False => feature disabled (weight forced to 0)."""
    rng = np.random.default_rng(seed)
    Zf = cs.zfeats
    nf = len(FEATURES)
    active = mask & (np.abs(Zf).reshape(-1, nf).max(0) > 0)        # drop constant features (e.g. proximity at k=0)

    def score_of(w):
        return float(fast_ndcg10(Zf @ w, cs).mean())

    def norm(w):
        w = w * active
        n = np.linalg.norm(w)
        return w / n if n > 0 else w

    cands = []
    for i in range(nf):
        if active[i]:
            e = np.zeros(nf); e[i] = 1.0
            cands.append(e)
    for _ in range(n_random):
        cands.append(norm(rng.normal(size=nf)))
    scored = sorted(((score_of(w), i) for i, w in enumerate(cands)), reverse=True)[:5]
    best_w, best = None, -1.0
    for s0, i in scored:
        w, cur = cands[i].copy(), s0
        for _ in range(passes):
            for f in np.where(active)[0]:
                for mult in (-2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2):
                    w2 = w.copy(); w2[f] = w[f] * mult if w[f] != 0 else 0.3 * mult
                    w2 = norm(w2)
                    s = score_of(w2)
                    if s > cur + 1e-9:
                        w, cur = w2, s
        if cur > best:
            best_w, best = w, cur
    return best_w, best


def fit_lr(cs: CandidateSet, mask: np.ndarray, C=1.0) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    nf = len(FEATURES)
    X = cs.zfeats[cs.valid][:, mask]
    y = cs.labels[cs.valid]
    clf = LogisticRegression(C=C, max_iter=500, class_weight="balanced")
    clf.fit(X, y)
    w = np.zeros(nf)
    w[mask] = clf.coef_[0]
    return w


def rrf_scores(cs: CandidateSet, k_rrf=60, feats=("sem", "ppr", "pr")) -> np.ndarray:
    out = np.zeros(cs.cand.shape, dtype=np.float32)
    for f in feats:
        j = FEATURES.index(f)
        x = np.where(cs.valid, cs.feats[:, :, j], -np.inf)
        if f == "ppr" and not np.any(cs.feats[:, :, j]):
            continue
        rank = np.argsort(np.argsort(-x, axis=1), axis=1)
        out += 1.0 / (k_rrf + rank + 1)
    return out


# ---------------------------------------------------------------------------
class HybridRec(Recommender):
    """mode in {linear, lr, rrf}.  `weights` is a dict {k_seeds: weight-vector} (linear / lr)."""

    def __init__(self, snap: Snapshot, cfg: dict, mode="linear", weights=None, name=None, feature_mask=None):
        super().__init__(snap)
        self.cfg, self.mode, self.weights = cfg, mode, weights or {}
        self.name = name or f"hybrid_{mode}"
        self.feature_mask = feature_mask
        self._cache = {}

    def candidate_set(self, queries: List[Query], k_seeds: int) -> CandidateSet:
        key = (id(queries), len(queries), k_seeds)
        if key not in self._cache:
            self._cache[key] = build_candidates(self.snap, queries, k_seeds, self.cfg)
        return self._cache[key]

    def score(self, cs: CandidateSet, k_seeds: int) -> np.ndarray:
        if self.mode == "rrf":
            return rrf_scores(cs)
        w = self.weights[k_seeds]
        return cs.zfeats @ w

    def recommend(self, queries, k_seeds, topn=100):
        cs = self.candidate_set(queries, k_seeds)
        s = np.where(cs.valid, self.score(cs, k_seeds), -np.inf)
        kk = min(topn, s.shape[1])
        top = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
        ts = np.take_along_axis(s, top, 1)
        order = np.argsort(-ts, axis=1, kind="stable")
        top = np.take_along_axis(top, order, 1)
        ranked = np.take_along_axis(cs.cand, top, 1)
        ranked[~np.take_along_axis(cs.valid, top, 1)] = -1
        if kk < topn:
            ranked = np.hstack([ranked, -np.ones((len(queries), topn - kk), dtype=ranked.dtype)])
        return ranked

    def explain(self, cs: CandidateSet, qi: int, k_seeds: int, j: int) -> dict:
        w = self.weights.get(k_seeds) if self.mode != "rrf" else None
        z = cs.zfeats[qi, j]
        return {f: float(z[i] * (w[i] if w is not None else 1.0)) for i, f in enumerate(FEATURES)}
