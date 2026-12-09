"""Citation-graph utilities (scipy.sparse; scales to millions of edges on one box).

Convention: A[i, j] = 1  <=>  paper i cites paper j  (rows = citing, cols = cited).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def build_adjacency(n: int, src: np.ndarray, dst: np.ndarray) -> sp.csr_matrix:
    A = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    A.data[:] = 1.0                      # collapse duplicates
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def pagerank(A: sp.csr_matrix, alpha: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    """Global PageRank on the citation graph.  Mass flows from a citing paper to the
    papers it cites, so heavily cited papers (authorities) receive high scores.
    Dangling nodes (papers with no in-corpus references) redistribute uniformly."""
    n = A.shape[0]
    out = np.asarray(A.sum(1)).ravel()
    inv = np.divide(1.0, out, out=np.zeros(n), where=out > 0)
    P_T = sp.diags(inv) @ A              # row-stochastic (non-dangling rows)
    P_T = P_T.T.tocsr()
    dangling = out == 0
    x = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        x_new = alpha * (P_T @ x + x[dangling].sum() / n) + (1 - alpha) / n
        if np.abs(x_new - x).sum() < tol:
            x = x_new
            break
        x = x_new
    return x / x.sum()


def symmetrize(A: sp.csr_matrix) -> sp.csr_matrix:
    S = (A + A.T).tocsr()
    S.data[:] = 1.0
    return S


def personalized_pagerank(S: sp.csr_matrix, seeds: list[list[int]], alpha: float = 0.5,
                          n_iter: int = 15) -> sp.csr_matrix | np.ndarray:
    """Batched personalised PageRank (random walk with restart) on a symmetric graph.

    seeds: list (one entry per query) of seed node-index lists.  Queries with no
    seed get an all-zero column (nothing to personalise on).
    Returns a dense (n, Q) float32 array of visiting probabilities.
    alpha = probability of continuing the walk; (1-alpha) = restart.
    """
    n = S.shape[0]
    Q = len(seeds)
    deg = np.asarray(S.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros(n), where=deg > 0)
    W = (S.T @ sp.diags(inv)).tocsr().astype(np.float32)   # column-stochastic transition
    R = np.zeros((n, Q), dtype=np.float32)
    for q, s in enumerate(seeds):
        if len(s):
            R[np.asarray(s), q] = 1.0 / len(s)
    X = R.copy()
    for _ in range(n_iter):
        X = alpha * (W @ X) + (1 - alpha) * R
    return X


def degree_stats(A: sp.csr_matrix) -> dict:
    indeg = np.asarray(A.sum(0)).ravel()
    outdeg = np.asarray(A.sum(1)).ravel()

    def q(x):
        return {f"p{p}": float(np.percentile(x, p)) for p in (50, 90, 99)} | {"max": float(x.max()), "mean": float(x.mean())}
    return {"n_nodes": int(A.shape[0]), "n_edges": int(A.nnz), "in_degree": q(indeg), "out_degree": q(outdeg),
            "frac_uncited": float((indeg == 0).mean()), "frac_no_refs": float((outdeg == 0).mean())}


def clustering_coefficient(S: sp.csr_matrix, sample: int | None = 5000, seed: int = 0) -> dict:
    """Local clustering coefficient on the undirected graph, for a node sample."""
    n = S.shape[0]
    rng = np.random.default_rng(seed)
    nodes = np.arange(n) if (sample is None or sample >= n) else rng.choice(n, sample, replace=False)
    deg = np.diff(S.indptr)
    cc = []
    for v in nodes:
        d = deg[v]
        if d < 2:
            cc.append(0.0)
            continue
        nb = S.indices[S.indptr[v]:S.indptr[v + 1]]
        tri = S[nb][:, nb].nnz / 2.0
        cc.append(tri / (d * (d - 1) / 2.0))
    cc = np.asarray(cc)
    return {"avg_local_clustering": float(cc.mean()), "sampled_nodes": int(len(nodes))}


def cocitation_row(A_csr: sp.csr_matrix, AT_csr: sp.csr_matrix, s: int) -> sp.csr_matrix:
    """Co-citation counts between seed s and every paper: (A^T A)[s, :]."""
    citers = AT_csr[s]                       # 1 x n: who cites s
    return (citers @ A_csr)                  # 1 x n: how many shared citers


def coupling_row(A_csr: sp.csr_matrix, AT_csr: sp.csr_matrix, s: int) -> sp.csr_matrix:
    """Bibliographic coupling between seed s and every paper: (A A^T)[s, :]."""
    refs = A_csr[s]                          # 1 x n: what s cites
    return (refs @ AT_csr)                   # 1 x n: shared references
