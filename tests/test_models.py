import numpy as np
from unittest.mock import patch

from paperrec import metrics as M
from paperrec.features import FEATURES, build_candidates
from paperrec.recommenders import baselines as B
from paperrec.recommenders.base import topn_from_scores, topn_from_shared_scores
from paperrec.recommenders.hybrid import HybridRec, fast_ndcg10, fit_lr, tune_weights


def test_bm25_prefers_matching_doc():
    from paperrec.text import BM25Index
    idx = BM25Index(["graph neural network citation", "cooking pasta recipe", "dense retrieval embeddings"], min_df=1)
    s = idx.scores(["citation graph"])[0]
    assert s.argmax() == 0


def test_lsa_and_faiss_self_retrieval(snap):
    D, I = snap.vindex.search(snap.Z[:20], 3)
    assert (I[:, 0] == np.arange(20)).mean() > 0.9


def test_baselines_exclude_seeds_and_have_valid_shape(snap, queries):
    qs = queries[:30]
    for cls in (B.RandomRec, B.CitationCountRec, B.PageRankRec, B.BM25Rec, B.TfidfRec, B.EmbeddingRec, B.GraphOnlyRec):
        r = cls(snap).recommend(qs, 3, 50)
        assert r.shape == (30, 50), cls
        for row, q in zip(r, qs):
            assert not set(q.seeds(3)) & set(row.tolist()), cls
            assert ((row >= -1) & (row < snap.m)).all()


def test_graph_only_cold_start_equals_pagerank(snap, queries):
    qs = queries[:10]
    a = B.GraphOnlyRec(snap).recommend(qs, 0, 20)
    b = B.PageRankRec(snap).recommend(qs, 0, 20)
    assert np.array_equal(a, b)


def test_embedding_beats_random(snap, queries):
    qs = queries[:100]
    t = [q.targets for q in qs]
    e = M.per_query_metrics(B.EmbeddingRec(snap).recommend(qs, 3, 100), t)["NDCG@10"].mean()
    r = M.per_query_metrics(B.RandomRec(snap).recommend(qs, 3, 100), t)["NDCG@10"].mean()
    assert e > 5 * r


def test_candidates_and_features(snap, queries, cfg):
    qs = queries[:20]
    cs = build_candidates(snap, qs, 3, cfg)
    assert cs.feats.shape[2] == len(FEATURES) and cs.valid.any(1).all()
    for qi, q in enumerate(qs):                       # seeds never candidates; labels consistent
        ids = cs.cand[qi][cs.valid[qi]]
        assert not set(q.seeds(3)) & set(ids.tolist())
        assert set(ids[cs.labels[qi][cs.valid[qi]]].tolist()) <= set(q.targets)
    # k=0 -> proximity features identically zero
    cs0 = build_candidates(snap, qs, 0, cfg)
    for f in ("ppr", "cocit", "coupl", "direct"):
        assert not cs0.feats[:, :, FEATURES.index(f)].any()


def test_candidate_ppr_is_processed_in_bounded_batches(snap, queries, cfg):
    qs = queries[:140]
    with patch.object(snap, "ppr", wraps=snap.ppr) as ppr:
        cs = build_candidates(snap, qs, 3, cfg)
    assert len(ppr.call_args_list) == 2
    assert all(len(call.args[0]) <= 128 for call in ppr.call_args_list)

    pp = snap.ppr([qs[0].seeds(3)])[:, 0]
    ids = cs.cand[0][cs.valid[0]]
    expected = np.log(pp[ids] + 1e-7)
    actual = cs.feats[0, cs.valid[0], FEATURES.index("ppr")]
    assert np.allclose(actual, expected)


def test_shared_score_baselines_match_per_query_ranking(snap, queries):
    qs = queries[:12]
    scores = np.arange(snap.m, dtype=np.float32)
    expected = topn_from_scores(np.broadcast_to(scores, (len(qs), snap.m)), qs, 3, 20)
    actual = topn_from_shared_scores(scores, qs, 3, 20)
    assert np.array_equal(actual, expected)


def test_fast_ndcg_matches_metric_module(snap, queries, cfg):
    qs = queries[:40]
    h = HybridRec(snap, cfg, "linear", {3: np.eye(len(FEATURES))[0]})
    cs = h.candidate_set(qs, 3)
    ranked = h.recommend(qs, 3, 20)
    ref = M.per_query_metrics(ranked, [q.targets for q in qs])["NDCG@10"]
    fast = fast_ndcg10(cs.zfeats @ np.eye(len(FEATURES))[0], cs)
    assert np.allclose(ref, fast, atol=1e-6)


def test_tuning_not_worse_than_best_single_feature(snap, queries, cfg):
    qs = queries[:80]
    h = HybridRec(snap, cfg, "linear", {})
    cs = h.candidate_set(qs, 3)
    w, s = tune_weights(cs, np.ones(len(FEATURES), bool), n_random=20, passes=1)
    singles = [fast_ndcg10(cs.zfeats[:, :, j], cs).mean() for j in range(len(FEATURES))]
    assert s >= max(singles) - 1e-9
    assert fit_lr(cs, np.ones(len(FEATURES), bool)).shape == (len(FEATURES),)


def test_hybrid_modes_run(snap, queries, cfg):
    qs = queries[:30]
    base = HybridRec(snap, cfg, "linear", {3: np.ones(len(FEATURES))})
    for mode in ("linear", "lr", "rrf"):
        h = HybridRec(snap, cfg, mode, {3: np.ones(len(FEATURES))})
        h._cache = base._cache
        r = h.recommend(qs, 3, 25)
        assert r.shape == (30, 25)
