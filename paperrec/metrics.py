"""Ranking metrics on binary relevance.  Inputs are (Q, K) boolean hit matrices
(`rel[q, r]` = item at rank r is a target) and the number of targets per query.

 * Recall@k : hits in top-k / |targets|
 * NDCG@k   : DCG with log2(rank+1) discount, ideal DCG uses min(|targets|, k) hits
 * MAP@k    : mean over queries of AP@k = sum_r P@r * rel_r / min(|targets|, k)
"""
from __future__ import annotations

import numpy as np


def hit_matrix(ranked: np.ndarray, targets: list[list[int]]) -> np.ndarray:
    rel = np.zeros(ranked.shape, dtype=bool)
    for r, t in enumerate(targets):
        rel[r] = np.isin(ranked[r], t) & (ranked[r] >= 0)
    return rel


def _disc(k):
    return 1.0 / np.log2(np.arange(2, k + 2))


def ndcg_at_k(rel: np.ndarray, n_rel: np.ndarray, k: int = 10) -> np.ndarray:
    k = min(k, rel.shape[1])
    d = _disc(k)
    dcg = (rel[:, :k] * d).sum(1)
    ideal_hits = np.minimum(n_rel, k)
    idcg = np.array([d[:h].sum() for h in ideal_hits])
    return np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)


def map_at_k(rel: np.ndarray, n_rel: np.ndarray, k: int = 10) -> np.ndarray:
    k = min(k, rel.shape[1])
    r = rel[:, :k].astype(float)
    prec = np.cumsum(r, 1) / np.arange(1, k + 1)
    ap = (prec * r).sum(1)
    denom = np.minimum(n_rel, k)
    return np.divide(ap, denom, out=np.zeros_like(ap), where=denom > 0)


def recall_at_k(rel: np.ndarray, n_rel: np.ndarray, k: int = 10) -> np.ndarray:
    k = min(k, rel.shape[1])
    return rel[:, :k].sum(1) / np.maximum(n_rel, 1)


def mrr(rel: np.ndarray) -> np.ndarray:
    first = np.where(rel.any(1), rel.argmax(1) + 1, 0)
    return np.divide(1.0, first, out=np.zeros(len(first)), where=first > 0)


def per_query_metrics(ranked, targets, ks=(10,), recall_ks=(10, 50, 100)) -> dict[str, np.ndarray]:
    rel = hit_matrix(ranked, targets)
    n_rel = np.array([len(t) for t in targets])
    out = {}
    for k in ks:
        out[f"NDCG@{k}"] = ndcg_at_k(rel, n_rel, k)
        out[f"MAP@{k}"] = map_at_k(rel, n_rel, k)
    for k in recall_ks:
        if k <= ranked.shape[1]:
            out[f"Recall@{k}"] = recall_at_k(rel, n_rel, k)
    out["MRR"] = mrr(rel)
    return out


# ---- beyond-accuracy ---------------------------------------------------------
def coverage(ranked: np.ndarray, pool_size: int, k: int = 10) -> float:
    r = ranked[:, :k]
    return float(np.unique(r[r >= 0]).size / pool_size)


def novelty(ranked: np.ndarray, indeg: np.ndarray, k: int = 10) -> float:
    """Mean self-information of recommended items, -log2 p(item cited)."""
    p = (indeg + 1) / (indeg.sum() + len(indeg))
    r = ranked[:, :k]
    r = r[r >= 0]
    return float((-np.log2(p[r])).mean())


def sliced_recall(ranked, targets, mask_fn, k=10) -> float:
    """Recall@k restricted to targets for which mask_fn(item) is True
    (e.g. cold / long-tail targets).  Returns nan if no such targets."""
    hit = tot = 0
    for r, t in enumerate(targets):
        tt = [x for x in t if mask_fn(x)]
        if not tt:
            continue
        tot += len(tt)
        hit += len(set(tt) & set(ranked[r, :k].tolist()))
    return hit / tot if tot else float("nan")
