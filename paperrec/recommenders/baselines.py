"""Baselines: random, citation-count, global PageRank, TF-IDF, BM25,
embedding-only (FAISS), graph-only (personalised PageRank)."""
from __future__ import annotations

import numpy as np

from .base import Recommender, chunks, topn_from_scores, topn_from_shared_scores


class RandomRec(Recommender):
    name = "random"

    def recommend(self, queries, k_seeds, topn=100):
        rng = np.random.default_rng(0)
        out = np.full((len(queries), topn), -1, dtype=np.int64)
        pool = np.arange(self.snap.m)
        for row, query in enumerate(queries):
            seeds = query.seeds(k_seeds)
            eligible = np.delete(pool, seeds) if seeds else pool
            count = min(topn, len(eligible))
            out[row, :count] = rng.choice(eligible, size=count, replace=False)
        return out


class CitationCountRec(Recommender):
    """Raw popularity: rank by in-degree inside the snapshot."""
    name = "citation_count"

    def recommend(self, queries, k_seeds, topn=100):
        scores = self.snap.indeg + 1e-6 * self.snap.pagerank
        return topn_from_shared_scores(scores, queries, k_seeds, topn)


class PageRankRec(Recommender):
    name = "pagerank"

    def recommend(self, queries, k_seeds, topn=100):
        return topn_from_shared_scores(self.snap.pagerank, queries, k_seeds, topn)


class TfidfRec(Recommender):
    name = "tfidf"

    def recommend(self, queries, k_seeds, topn=100):
        out = []
        for _, qs in chunks(queries, 256):
            out.append(topn_from_scores(self.snap.tfidf.scores([q.text for q in qs]), qs, k_seeds, topn))
        return np.vstack(out)


class BM25Rec(Recommender):
    name = "bm25"

    def recommend(self, queries, k_seeds, topn=100):
        out = []
        for _, qs in chunks(queries, 256):
            out.append(topn_from_scores(self.snap.bm25.scores([q.text for q in qs]), qs, k_seeds, topn))
        return np.vstack(out)


class EmbeddingRec(Recommender):
    """Dense semantic retrieval only (cosine over document embeddings via FAISS)."""
    name = "embedding_only"

    def recommend(self, queries, k_seeds, topn=100):
        out = []
        for _, qs in chunks(queries, 512):
            Zq = self.snap.embed_queries([q.text for q in qs])
            _, I = self.snap.vindex.search(Zq, topn + 8)       # +8 slack for seed masking
            for r, q in enumerate(qs):
                seeds = set(q.seeds(k_seeds))
                row = [i for i in I[r] if i not in seeds and i >= 0][:topn]
                out.append(row + [-1] * (topn - len(row)))
        return np.asarray(out)


class GraphOnlyRec(Recommender):
    """Personalised PageRank from the seed papers on the citation graph.
    With no seeds it degrades to global PageRank (the classic cold-start failure)."""
    name = "graph_only"

    def recommend(self, queries, k_seeds, topn=100):
        out = []
        for _, qs in chunks(queries, 128):
            X = self.snap.ppr([q.seeds(k_seeds) for q in qs]).T            # (Q, m)
            has = np.array([len(q.seeds(k_seeds)) > 0 for q in qs])
            X = np.where(has[:, None], X + 1e-9 * self.snap.pagerank[None, :], self.snap.pagerank[None, :])
            out.append(topn_from_scores(X, qs, k_seeds, topn))
        return np.vstack(out)
