import numpy as np

from paperrec import metrics as M


def test_ndcg_perfect_and_zero():
    rel = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=bool)
    n = np.array([2, 2])
    nd = M.ndcg_at_k(rel, n, 4)
    assert nd[0] == 1.0 and nd[1] == 0.0


def test_ndcg_known_value():
    # single relevant item at rank 3, 1 target: DCG = 1/log2(4)=0.5, IDCG = 1
    rel = np.array([[0, 0, 1, 0]], dtype=bool)
    assert np.isclose(M.ndcg_at_k(rel, np.array([1]), 4)[0], 0.5)


def test_map_known_value():
    # hits at ranks 1 and 3, 2 targets: AP = (1/1 + 2/3)/2
    rel = np.array([[1, 0, 1, 0]], dtype=bool)
    assert np.isclose(M.map_at_k(rel, np.array([2]), 4)[0], (1 + 2 / 3) / 2)


def test_map_normalises_by_min_targets_k():
    rel = np.array([[1, 1]], dtype=bool)
    assert np.isclose(M.map_at_k(rel, np.array([50]), 2)[0], 1.0)   # ideal list for k=2


def test_recall_and_mrr():
    rel = np.array([[0, 1, 0, 1]], dtype=bool)
    assert np.isclose(M.recall_at_k(rel, np.array([4]), 4)[0], 0.5)
    assert np.isclose(M.mrr(rel)[0], 0.5)


def test_hit_matrix_ignores_padding():
    ranked = np.array([[3, -1, 5]])
    rel = M.hit_matrix(ranked, [[-1, 5]])
    assert rel.tolist() == [[False, False, True]]


def test_coverage_novelty():
    ranked = np.array([[0, 1], [1, 2]])
    assert np.isclose(M.coverage(ranked, 6, 2), 3 / 6)
    assert M.novelty(ranked, np.array([10, 0, 0, 0, 0, 0])) > 0
