"""Compute degrees + PageRank for the synthetic corpus with Spark and check they match the scipy implementation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import time

import numpy as np

from paperrec import graph as G
from paperrec.data.synthetic import generate_corpus
from paperrec.spark_graph import degrees, get_spark, pagerank

c = generate_corpus(n_papers=5000, seed=0)
src, dst = c.edge_arrays()
A = G.build_adjacency(len(c), src, dst)
t = time.time(); ref = G.pagerank(A); t_sp = time.time() - t
spark = get_spark()
e = spark.createDataFrame(list(zip(src.tolist(), dst.tolist())), ["src", "dst"])
nodes = spark.createDataFrame([(i,) for i in range(len(c))], ["id"])
t = time.time(); pr = pagerank(spark, e, nodes, iters=60).toPandas().set_index("id").pagerank.sort_index().to_numpy(); t_spark = time.time() - t
print(f"scipy {t_sp:.2f}s | spark {t_spark:.2f}s | max |diff| = {np.abs(pr - ref).max():.2e}")
degrees(e).show(5)
