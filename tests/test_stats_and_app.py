import numpy as np
import pytest

from paperrec import stats as ST


def test_bootstrap_detects_difference():
    rng = np.random.default_rng(0)
    b = rng.random(300) * 0.3
    a = b + 0.1 + rng.normal(0, 0.02, 300)
    r = ST.paired_bootstrap(a, b, n_boot=2000)
    assert r["ci_lo"] > 0 and r["p_boot"] < 0.01 and ST.wilcoxon(a, b) < 0.01


def test_bootstrap_no_difference():
    x = np.random.default_rng(1).random(200)
    r = ST.paired_bootstrap(x, x.copy(), n_boot=500)
    assert r["mean_diff"] == 0 and ST.wilcoxon(x, x) == 1.0


def test_flask_app_end_to_end(cfg):
    from paperrec.app.server import create_app
    from paperrec.app.service import RecService
    svc = RecService(cfg)
    client = create_app(svc).test_client()
    assert client.get("/").status_code == 200
    info = client.get("/api/info").get_json()
    assert info["papers"] > 100
    smp = client.get("/api/sample?seed=1").get_json()
    seeds = [p["id"] for p in smp["seeds"]]
    for method in ("hybrid_linear", "hybrid_rrf", "embedding_only", "graph_only", "bm25"):
        r = client.post("/api/recommend", json={"title": smp["title"], "abstract": smp["abstract"], "seeds": seeds, "method": method})
        j = r.get_json()
        assert r.status_code == 200 and len(j["results"]) == 10, method
        assert not set(seeds) & {p["id"] for p in j["results"]}
    r0 = client.post("/api/recommend", json={"title": "x", "abstract": "", "seeds": [], "method": "hybrid_linear"})
    assert r0.status_code == 200
    assert client.post("/api/recommend", json={"title": "x", "method": "nope"}).status_code == 400
    assert len(client.get("/api/search?q=" + smp["title"].split()[0]).get_json()) >= 0


def test_spark_matches_scipy():
    import shutil
    pytest.importorskip("pyspark")
    if not shutil.which("java"):
        pytest.skip("Java runtime not found")
    from paperrec import graph as G
    from paperrec.spark_graph import degrees, get_spark, pagerank
    rng = np.random.default_rng(0)
    n = 300
    src = rng.integers(1, n, 2000); dst = (src * rng.random(2000) ** 2).astype(int)
    A = G.build_adjacency(n, src, dst)
    ref = G.pagerank(A)
    spark = get_spark(shuffle_partitions=4)
    e = spark.createDataFrame([(int(a), int(b)) for a, b in zip(*A.nonzero())], ["src", "dst"])
    nodes = spark.createDataFrame([(i,) for i in range(n)], ["id"])
    got = pagerank(spark, e, nodes, iters=100).toPandas().set_index("id").pagerank.sort_index().to_numpy()
    assert np.abs(got - ref).max() < 1e-6 and abs(got.sum() - 1) < 1e-9
    deg = degrees(e).toPandas().set_index("id")
    assert np.array_equal(deg.loc[deg.index, "in_degree"].to_numpy(), np.asarray(A.sum(0)).ravel()[deg.index.to_numpy()])
