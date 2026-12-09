"""Embedding-quality validation, graph statistics and stage-1 latency."""
from __future__ import annotations

import time

import numpy as np

from . import graph as G
from .protocol import Snapshot


def embedding_report(snap: Snapshot, corpus, n_probe=200, k=10, seed=0, manual_n=25) -> tuple[dict, list[dict]]:
    """Automatic + manual-inspection material for embedding quality.

    Automatic: neighbour-citation agreement@k = fraction of a paper's k nearest
    embedding neighbours that are *citation-connected within the snapshot graph*
    (cites / cited-by / co-cited), versus the same quantity for random papers.
    (Uses only snapshot edges, so no future information.)  For synthetic data
    the hidden topic label gives an additional purity@k.
    Manual: a CSV-ready list of probe papers with neighbours, blank judgement column.
    """
    rng = np.random.default_rng(seed)
    m = snap.m
    probe = rng.choice(m, min(n_probe, m), replace=False)
    _, I = snap.vindex.search(snap.Z[probe], k + 1)
    S = snap.S
    linked = nbr_n = 0
    rand_linked = 0
    for r, p in enumerate(probe):
        nn = [x for x in I[r] if x != p][:k]
        two_hop = S[p] @ S
        row = set(S[p].indices.tolist()) | set(two_hop.indices.tolist())
        linked += sum(x in row for x in nn)
        nbr_n += len(nn)
        rn = rng.choice(m, k, replace=False)
        rand_linked += sum(x in row for x in rn)
    rep = {"probe_papers": int(len(probe)), "k": k,
           "neighbour_citation_agreement": linked / max(nbr_n, 1),
           "random_citation_agreement": rand_linked / max(nbr_n, 1)}
    if corpus.topic is not None:
        pur = np.mean([np.mean(corpus.topic[[x for x in I[r] if x != p][:k]] == corpus.topic[p])
                       for r, p in enumerate(probe)])
        rep["topic_purity_at_k (synthetic only)"] = float(pur)
    manual = []
    for r, p in enumerate(probe[:manual_n]):
        nn = [x for x in I[r] if x != p][:5]
        manual.append({"paper": corpus.titles[p], "year": int(corpus.years[p]),
                       "neighbours": [corpus.titles[x] for x in nn], "manual_judgement(1-5)": ""})
    return rep, manual


def graph_report(snap: Snapshot) -> dict:
    rep = G.degree_stats(snap.A)
    rep.update(G.clustering_coefficient(snap.S, sample=3000))
    top = np.argsort(-snap.pagerank)[:5].tolist()
    rep["top_pagerank_nodes"] = top
    return rep


def stage1_latency(snap: Snapshot, n_queries=200, k=1000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    Z = snap.Z[rng.choice(snap.m, min(n_queries, snap.m), replace=False)]
    lat = []
    for z in Z:
        t = time.perf_counter()
        snap.vindex.search(z[None, :], k)
        lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)
    return {"index": snap.vindex.kind, "n_docs": int(snap.m), "dim": int(snap.Z.shape[1]), "top_k": k,
            "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95))}
