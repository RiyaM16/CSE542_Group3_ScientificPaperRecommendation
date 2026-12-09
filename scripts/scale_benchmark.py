"""Scale benchmark at the size promised in the proposal: 100k papers, ~5M citation edges,
384-d embeddings.  Embeddings and edges are synthetic (random with cluster structure) --
this measures systems cost (FAISS latency, PageRank, PPR, graph stats), not accuracy.

    python scripts/scale_benchmark.py --n 100000 --edges 5000000 --out results/scale_benchmark.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import time

import numpy as np

from paperrec import graph as G
from paperrec.embed import VectorIndex


def ms(f, *a, **k):
    t = time.perf_counter(); r = f(*a, **k); return r, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000); ap.add_argument("--edges", type=int, default=5_000_000)
    ap.add_argument("--dim", type=int, default=384); ap.add_argument("--out", default="results/scale_benchmark.json")
    ap.add_argument("--queries", type=int, default=300)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {"n_papers": a.n, "n_edges_requested": a.edges, "dim": a.dim}

    # --- graph: preferential attachment-ish (citing paper i cites earlier papers, power-law targets)
    t = time.perf_counter()
    src = rng.integers(1, a.n, a.edges)
    u = rng.random(a.edges)
    dst = np.minimum((src * u ** 2.5).astype(np.int64), src - 1)       # earlier papers, skewed to old ones
    A, t_build = ms(G.build_adjacency, a.n, src, dst)
    res.update(edges_after_dedup=int(A.nnz), t_build_adjacency_s=t_build)
    _, res["t_pagerank_s"] = ms(G.pagerank, A)
    S = G.symmetrize(A)
    st, res["t_degree_stats_s"] = ms(G.degree_stats, A); res["degree_stats"] = st
    cc, res["t_clustering_sample3000_s"] = ms(G.clustering_coefficient, S, 3000); res["clustering"] = cc
    seeds = [list(rng.integers(0, a.n, 3)) for _ in range(128)]
    _, res["t_ppr_batch128_s"] = ms(G.personalized_pagerank, S, seeds)

    # --- embeddings + FAISS
    centers = rng.normal(size=(200, a.dim)).astype(np.float32)
    Z = centers[rng.integers(0, 200, a.n)] + 0.7 * rng.normal(size=(a.n, a.dim)).astype(np.float32)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    Q = Z[rng.choice(a.n, a.queries, replace=False)] + 0.05 * rng.normal(size=(a.queries, a.dim)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    exact_I = None
    for kind in ("flat", "hnsw"):
        idx, tb = ms(VectorIndex, Z, kind)
        lat = []
        for q in Q:
            t0 = time.perf_counter(); D, I = idx.search(q[None], 1000); lat.append((time.perf_counter() - t0) * 1e3)
        entry = {"build_s": tb, "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95))}
        _, I = idx.search(Q, 1000)
        if kind == "flat":
            exact_I = I
        else:
            entry["recall_vs_exact@1000"] = float(np.mean([len(set(I[i]) & set(exact_I[i])) / 1000 for i in range(len(Q))]))
        res[f"faiss_{kind}_top1000"] = entry
    res["meets_proposal_latency_target_100ms"] = bool(res["faiss_flat_top1000"]["p95_ms"] < 100)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
