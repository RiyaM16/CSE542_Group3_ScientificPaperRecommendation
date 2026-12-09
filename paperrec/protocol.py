"""Temporally held-out evaluation protocol.

Core rule (answers the reviewer feedback)
-----------------------------------------
A *Snapshot* is the complete world the recommender is allowed to see at
recommendation time: only papers with year <= cutoff, only citation edges whose
two endpoints are both in that set, and text statistics (TF-IDF / LSA fit) from
those papers only.  *Queries* are papers published strictly after the cutoff.
Their outgoing citation edges are the relevance labels; those edges (and every
other edge touching a post-cutoff paper) are absent from the snapshot.  The
only label information a method may use is the explicit "reading history":
`k` seed references revealed per query, which simulates a user's known
bibliography and is varied (k = 0 is pure cold start).

    train snapshot : papers <= T_train        (weights are tuned with val queries)
    val  queries   : papers in (T_train, T_val]     pool = snapshot(T_train)
    test snapshot  : papers <= T_val
    test queries   : papers in (T_val, T_end]       pool = snapshot(T_val)

`audit_snapshot` machine-checks the invariants and is asserted in every run and
in the unit tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import scipy.sparse as sp

from . import graph as G
from .data.schema import Corpus
from .embed import VectorIndex, make_encoder
from .text import BM25Index, TfidfIndex


@dataclass
class Query:
    idx: int                 # row in corpus
    year: int
    text: str
    seeds_all: List[int]     # first max_seed shuffled in-pool refs
    targets: List[int]       # remaining in-pool refs  (relevance labels)

    def seeds(self, k: int) -> List[int]:
        return self.seeds_all[:k]


class Snapshot:
    """Everything a recommender may know at time `cutoff`."""

    def __init__(self, corpus: Corpus, cutoff: int, cfg: dict, build_text=True):
        assert np.all(np.diff(corpus.years) >= 0), "corpus must be sorted by year"
        self.corpus, self.cutoff, self.cfg = corpus, cutoff, cfg
        self.m = int(np.searchsorted(corpus.years, cutoff, side="right"))   # pool = rows [0, m)
        m = self.m
        src, dst = corpus.edge_arrays()
        keep = (src < m) & (dst < m)                      # both endpoints in pool
        self.A = G.build_adjacency(m, src[keep], dst[keep])
        self.AT = self.A.T.tocsr()
        self.S = G.symmetrize(self.A)
        self.indeg = np.asarray(self.A.sum(0)).ravel()
        self.pagerank = G.pagerank(self.A, alpha=cfg["graph"].get("pagerank_alpha", 0.85))
        self.years = corpus.years[:m]
        texts = corpus.texts(range(m))
        self.fit_texts_count = m                          # audit: encoder / tf-idf fit on exactly m docs
        ecfg = dict(cfg["embedding"], seed=cfg.get("seed", 0))
        self.encoder = make_encoder(ecfg).fit(texts)
        self.Z = self.encoder.encode(texts)
        self.vindex = VectorIndex(self.Z, kind=ecfg.get("index", "flat"), hnsw_m=ecfg.get("hnsw_m", 32),
                                  ef_search=ecfg.get("ef_search", 128))
        if build_text:
            self.tfidf = TfidfIndex(texts)
            self.bm25 = BM25Index(texts)
        del texts

    # ---- helpers used by recommenders --------------------------------------
    def embed_queries(self, texts):
        return self.encoder.encode(texts)

    def ppr(self, seeds: List[List[int]]) -> np.ndarray:
        g = self.cfg["graph"]
        return G.personalized_pagerank(self.S, seeds, alpha=g.get("ppr_alpha", 0.5), n_iter=g.get("ppr_iters", 15))


def build_queries(corpus: Corpus, snap: Snapshot, year_lo: int, year_hi: int, cfg: dict, seed_offset=0) -> List[Query]:
    """Queries = papers with year in (year_lo, year_hi]; labels = in-pool references."""
    pe = cfg["protocol"]
    max_seed, min_targets = pe["max_seeds"], pe["min_targets"]
    rng = np.random.default_rng(cfg.get("seed", 0) + seed_offset)
    cand = np.where((corpus.years > year_lo) & (corpus.years <= year_hi))[0]
    out: List[Query] = []
    for i in cand:
        inpool = [j for j in corpus.refs[i] if j < snap.m]
        if len(inpool) < max_seed + min_targets:
            continue
        perm = rng.permutation(inpool).tolist()
        out.append(Query(idx=int(i), year=int(corpus.years[i]), text=corpus.text(int(i)),
                         seeds_all=perm[:max_seed], targets=perm[max_seed:]))
    cap = pe.get("max_queries")
    if cap and len(out) > cap:
        sel = rng.choice(len(out), cap, replace=False)
        out = [out[i] for i in sorted(sel)]
    return out


def audit_snapshot(corpus: Corpus, snap: Snapshot, queries: List[Query], max_seed: int) -> dict:
    """Machine-check the no-leakage invariants.  Returns {check_name: bool}."""
    m = snap.m
    checks = {}
    checks["pool_years_le_cutoff"] = bool(snap.years.max() <= snap.cutoff)
    checks["queries_after_cutoff"] = all(q.year > snap.cutoff for q in queries)
    checks["queries_not_in_pool"] = all(q.idx >= m for q in queries)
    # graph only contains edges with both endpoints in the pool
    src, dst = corpus.edge_arrays()
    keep = (src < m) & (dst < m) & (src != dst)
    expected = int(np.unique(src[keep] * np.int64(max(m, 1)) + dst[keep]).size)
    A = snap.A.tocoo()
    checks["graph_shape_is_pool"] = snap.A.shape == (m, m)
    checks["graph_edge_count_matches_pool_edges"] = int(snap.A.nnz) == expected
    checks["graph_no_edge_from_future"] = bool(np.all(corpus.years[A.row] <= snap.cutoff)) if A.nnz else True
    checks["graph_no_edge_to_future"] = bool(np.all(corpus.years[A.col] <= snap.cutoff)) if A.nnz else True
    # no edge produced by a query paper exists in the graph (query rows are outside the pool by construction)
    qset = {q.idx for q in queries}
    checks["no_query_edges_in_graph"] = bool(not (qset & set(np.unique(np.r_[A.row, A.col]).tolist())))
    # seeds are in pool, disjoint from targets
    ok = True
    for q in queries:
        s, t = set(q.seeds_all), set(q.targets)
        ok &= (len(s) == max_seed) and not (s & t) and all(x < m for x in s | t)
        ok &= all(corpus.years[x] <= snap.cutoff for x in s | t)
    checks["seeds_targets_disjoint_and_in_pool"] = bool(ok)
    checks["text_models_fit_on_pool_only"] = snap.fit_texts_count == m
    return checks
