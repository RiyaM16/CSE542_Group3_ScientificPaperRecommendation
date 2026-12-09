import networkx as nx
import numpy as np
import scipy.sparse as sp

from paperrec import graph as G


def _toy():
    src = np.array([0, 0, 1, 2, 3, 3, 4]); dst = np.array([1, 2, 2, 3, 1, 4, 0])
    return G.build_adjacency(5, src, dst), src, dst


def test_pagerank_matches_networkx():
    A, src, dst = _toy()
    pr = G.pagerank(A)
    g = nx.DiGraph(); g.add_nodes_from(range(5)); g.add_edges_from(zip(src.tolist(), dst.tolist()))
    ref = nx.pagerank(g, alpha=0.85, tol=1e-12)
    assert np.allclose(pr, [ref[i] for i in range(5)], atol=1e-6)
    assert np.isclose(pr.sum(), 1.0)


def test_pagerank_with_dangling_nodes():
    A = G.build_adjacency(4, np.array([0, 1]), np.array([2, 2]))     # 2 and 3 dangling
    pr = G.pagerank(A)
    assert np.isclose(pr.sum(), 1.0) and pr[2] == pr.max()


def test_ppr_matches_networkx_personalised():
    A, src, dst = _toy()
    S = G.symmetrize(A)
    X = G.personalized_pagerank(S, [[0]], alpha=0.85, n_iter=200)[:, 0]
    g = nx.Graph(); g.add_nodes_from(range(5)); g.add_edges_from(zip(src.tolist(), dst.tolist()))
    ref = nx.pagerank(g, alpha=0.85, personalization={0: 1.0}, tol=1e-12)
    assert np.allclose(X / X.sum(), [ref[i] for i in range(5)], atol=1e-4)


def test_ppr_no_seed_is_zero():
    A, _, _ = _toy()
    X = G.personalized_pagerank(G.symmetrize(A), [[]], n_iter=5)
    assert not X.any()


def test_degree_and_clustering():
    A, _, _ = _toy()
    st = G.degree_stats(A)
    assert st["n_edges"] == 7 and st["in_degree"]["max"] == 2
    tri = G.symmetrize(G.build_adjacency(3, np.array([0, 1, 2]), np.array([1, 2, 0])))
    assert np.isclose(G.clustering_coefficient(tri, None)["avg_local_clustering"], 1.0)


def test_cocitation_and_coupling():
    # papers 3,4 both cite 0 and 1 ; paper 5 cites 0 only
    A = G.build_adjacency(6, np.array([3, 3, 4, 4, 5]), np.array([0, 1, 0, 1, 0]))
    AT = A.T.tocsr()
    co = G.cocitation_row(A, AT, 0).toarray().ravel()
    assert co[1] == 2 and co[0] == 3          # 0 and 1 co-cited twice
    cp = G.coupling_row(A, AT, 3).toarray().ravel()
    assert cp[4] == 2 and cp[5] == 1
