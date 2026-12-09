"""Feature extraction for the stage-2 reranker.

Stage 1 (candidate generation)  = FAISS top-K by semantic similarity
                                  ∪ graph expansion around the seed papers.
Stage 2 (features per candidate) =
    sem     cosine(query embedding, candidate embedding)
    lex     TF-IDF cosine (lexical agreement)
    pr      log global PageRank                 (authority)
    indeg   log1p citation count                (popularity)
    ppr     log personalised PageRank from seeds (citation proximity, multi-hop)
    cocit   co-citation similarity to seeds     (cited together by others)
    coupl   bibliographic coupling to seeds     (cite the same references)
    direct  share of seeds directly linked to the candidate
    age     log1p(query year - candidate year)  (recency prior)
"""
from __future__ import annotations

from typing import List

import numpy as np

from .protocol import Query, Snapshot

FEATURES = ["sem", "lex", "pr", "indeg", "ppr", "cocit", "coupl", "direct", "age"]
GROUPS = {
    "semantic": ["sem"],
    "lexical": ["lex"],
    "authority": ["pr", "indeg"],
    "proximity": ["ppr", "cocit", "coupl", "direct"],
    "recency": ["age"],
}


class CandidateSet:
    """Padded candidate tensor for a batch of queries at one seed count k."""

    def __init__(self, cand: np.ndarray, feats: np.ndarray, labels: np.ndarray, n_targets: np.ndarray,
                 stage1_recall: float):
        self.cand, self.feats, self.labels, self.n_targets = cand, feats, labels, n_targets
        self.valid = cand >= 0
        self.stage1_recall = stage1_recall


def zscore(F: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-query, per-feature standardisation over valid candidates."""
    v = valid[..., None]
    cnt = np.maximum(v.sum(1, keepdims=True), 1)
    mu = (F * v).sum(1, keepdims=True) / cnt
    var = (((F - mu) * v) ** 2).sum(1, keepdims=True) / cnt
    sd = np.sqrt(var)
    Z = np.where(sd > 1e-9, (F - mu) / np.maximum(sd, 1e-9), 0.0)
    return (Z * v).astype(np.float32)


def build_candidates(snap: Snapshot, queries: List[Query], k_seeds: int, cfg: dict) -> CandidateSet:
    hcfg = cfg["hybrid"]
    K = hcfg["stage1_k"]
    expand = hcfg.get("graph_expansion", True)
    exp_cap = hcfg.get("expansion_cap", 300)
    m, A, AT, S = snap.m, snap.A, snap.AT, snap.S
    outdeg = np.asarray(A.sum(1)).ravel()
    lpr = np.log(snap.pagerank * m + 1e-12).astype(np.float32)
    lindeg = np.log1p(snap.indeg).astype(np.float32)
    Q = len(queries)

    Zq = snap.embed_queries([q.text for q in queries])
    _, I = snap.vindex.search(Zq, K)
    Xq = snap.tfidf.transform([q.text for q in queries])
    seeds = [q.seeds(k_seeds) for q in queries]
    # Keep only candidate PPR scores, not a dense query-by-pool matrix.
    cand_lists = []
    ppr_scores = []
    for a in range(0, Q, 128):
        end = min(a + 128, Q)
        ppr_batch = snap.ppr(seeds[a:end]).T                   # (chunk, m)
        for local, qi in enumerate(range(a, end)):
            pp = ppr_batch[local]
            c = list(I[qi])
            if expand and seeds[qi]:
                nb = np.unique(np.concatenate([S.indices[S.indptr[s]:S.indptr[s + 1]] for s in seeds[qi]]))
                top = np.argpartition(-pp, min(exp_cap, m - 1))[:exp_cap]
                top = top[pp[top] > 0]
                c = c + nb.tolist() + top.tolist()
            sset = set(seeds[qi])
            seen, uniq = set(), []
            for x in c:
                if x >= 0 and x not in sset and x not in seen:
                    seen.add(x)
                    uniq.append(x)
            cand_lists.append(uniq)
            ppr_scores.append(pp[uniq].copy())
        del ppr_batch
    C = max(len(c) for c in cand_lists)
    cand = -np.ones((Q, C), dtype=np.int64)
    for qi, c in enumerate(cand_lists):
        cand[qi, :len(c)] = c

    F = np.zeros((Q, C, len(FEATURES)), dtype=np.float32)
    labels = np.zeros((Q, C), dtype=bool)
    hit_targets = 0
    tot_targets = 0
    fi = {f: i for i, f in enumerate(FEATURES)}
    for qi, q in enumerate(queries):
        ids = cand[qi]
        v = ids >= 0
        ci = ids[v]
        F[qi, v, fi["sem"]] = snap.Z[ci] @ Zq[qi]
        F[qi, v, fi["lex"]] = (snap.tfidf.X[ci] @ Xq[qi].T).toarray().ravel()
        F[qi, v, fi["pr"]] = lpr[ci]
        F[qi, v, fi["indeg"]] = lindeg[ci]
        F[qi, v, fi["age"]] = np.log1p(np.maximum(q.year - snap.years[ci], 0))
        sd = seeds[qi]
        if sd:
            F[qi, v, fi["ppr"]] = np.log(ppr_scores[qi] + 1e-7)
            co = np.zeros(m, dtype=np.float32)
            cp = np.zeros(m, dtype=np.float32)
            dr = np.zeros(m, dtype=np.float32)
            for s in sd:
                r = (AT[s] @ A).tocoo()
                co[r.col] += r.data / np.sqrt((snap.indeg[s] + 1) * (snap.indeg[r.col] + 1))
                r = (A[s] @ AT).tocoo()
                cp[r.col] += r.data / np.sqrt(max(outdeg[s], 1) * np.maximum(outdeg[r.col], 1))
                dr[S.indices[S.indptr[s]:S.indptr[s + 1]]] += 1.0
            F[qi, v, fi["cocit"]] = co[ci]
            F[qi, v, fi["coupl"]] = cp[ci]
            F[qi, v, fi["direct"]] = dr[ci] / len(sd)
        labels[qi, v] = np.isin(ci, q.targets)
        hit_targets += labels[qi].sum()
        tot_targets += len(q.targets)
    n_targets = np.array([len(q.targets) for q in queries])
    cs = CandidateSet(cand, F, labels, n_targets, stage1_recall=hit_targets / max(tot_targets, 1))
    cs.zfeats = zscore(F, cs.valid)
    return cs
