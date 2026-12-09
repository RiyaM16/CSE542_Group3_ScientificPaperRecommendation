"""The reviewer-requested guarantee: relevance-label edges are unavailable at recommendation time."""
import numpy as np
import pytest

from paperrec import graph as G
from paperrec.protocol import Snapshot, audit_snapshot, build_queries


def test_snapshot_pool_and_queries_are_temporally_disjoint(corpus, snap, queries, cfg):
    assert snap.years.max() <= snap.cutoff
    assert len(queries) > 20
    assert all(q.year > snap.cutoff and q.idx >= snap.m for q in queries)


def test_audit_passes(corpus, snap, queries, cfg):
    res = audit_snapshot(corpus, snap, queries, cfg["protocol"]["max_seeds"])
    assert all(res.values()), res


def test_graph_has_no_edge_touching_future_paper(corpus, snap):
    A = snap.A.tocoo()
    assert A.shape == (snap.m, snap.m)
    assert (corpus.years[A.row] <= snap.cutoff).all() and (corpus.years[A.col] <= snap.cutoff).all()


def test_query_labels_not_recoverable_from_graph(corpus, snap, queries):
    """A query paper's outgoing edges (its labels) must not exist anywhere in the snapshot adjacency."""
    for q in queries[:50]:
        assert q.idx >= snap.m                       # node does not exist in the graph
    # citation count of any pool paper must equal edges from *pool* papers only
    src, dst = corpus.edge_arrays()
    keep = (src < snap.m) & (dst < snap.m)
    ref = np.bincount(dst[keep], minlength=snap.m)
    assert np.array_equal(ref, snap.indeg.astype(int))


def test_seeds_and_targets(queries, cfg):
    ms = cfg["protocol"]["max_seeds"]
    for q in queries:
        assert len(q.seeds_all) == ms and len(q.targets) >= cfg["protocol"]["min_targets"]
        assert not set(q.seeds_all) & set(q.targets)
        assert q.seeds(0) == [] and q.seeds(2) == q.seeds_all[:2]


def test_queries_deterministic(corpus, snap, cfg):
    a = build_queries(corpus, snap, snap.cutoff, cfg["protocol"]["test_end"], cfg)
    b = build_queries(corpus, snap, snap.cutoff, cfg["protocol"]["test_end"], cfg)
    assert [q.targets for q in a] == [q.targets for q in b]


def test_audit_detects_leaked_edges(corpus, snap, queries, cfg):
    """Negative control: an edge that is not a pool-internal citation must fail the audit."""
    import scipy.sparse as sp
    bad = Snapshot(corpus, snap.cutoff, cfg, build_text=False)
    A = bad.A.tolil()
    i, j = 0, 1
    assert A[i, j] == 0
    A[i, j] = 1                                   # fabricated edge, e.g. a label leaked into the graph
    bad.A = A.tocsr()
    res = audit_snapshot(corpus, bad, queries, cfg["protocol"]["max_seeds"])
    assert not res["graph_edge_count_matches_pool_edges"]


def test_audit_detects_query_inside_pool(corpus, snap, queries, cfg):
    from paperrec.protocol import Query
    q = queries[0]
    leaked = Query(idx=5, year=snap.cutoff - 1, text="x", seeds_all=q.seeds_all, targets=q.targets)
    res = audit_snapshot(corpus, snap, [leaked], cfg["protocol"]["max_seeds"])
    assert not res["queries_after_cutoff"] and not res["queries_not_in_pool"]


def test_text_models_fit_on_pool_only(snap):
    assert snap.Z.shape[0] == snap.m == snap.fit_texts_count
    assert snap.tfidf.X.shape[0] == snap.m
