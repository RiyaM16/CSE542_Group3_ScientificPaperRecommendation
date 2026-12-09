"""Distributed graph statistics + PageRank in PySpark (the 'Big Data' path).

The single-machine scipy implementation in `graph.py` handles ~10^6 nodes / 10^7
edges.  Beyond that (full S2ORC: ~10^8 papers / 10^9 edges) the same two
quantities needed by the recommender -- degrees and global PageRank -- can be
computed on a Spark cluster with this module and written to parquet, then loaded
as the `pr` / `indeg` features.  Personalised PageRank, co-citation and
bibliographic coupling are computed per query on a neighbourhood subgraph and
therefore stay cheap.

Input edge table : parquet/CSV/DataFrame with columns (src, dst) = src cites dst.
"""
from __future__ import annotations


def get_spark(app="paperrec", master="local[*]", shuffle_partitions=8):
    from pyspark.sql import SparkSession
    return (SparkSession.builder.appName(app).master(master)
            .config("spark.sql.shuffle.partitions", shuffle_partitions)
            .config("spark.ui.enabled", "false").config("spark.driver.memory", "2g").getOrCreate())


def degrees(edges):
    """edges: DataFrame(src, dst).  Returns DataFrame(id, in_degree, out_degree)."""
    from pyspark.sql import functions as F
    e = edges.dropDuplicates(["src", "dst"]).filter("src != dst")
    out_d = e.groupBy("src").agg(F.count("*").alias("out_degree")).withColumnRenamed("src", "id")
    in_d = e.groupBy("dst").agg(F.count("*").alias("in_degree")).withColumnRenamed("dst", "id")
    return in_d.join(out_d, "id", "full_outer").fillna(0)


def pagerank(spark, edges, nodes=None, alpha=0.85, iters=30, tol=1e-9):
    """Power-iteration PageRank with dangling-mass redistribution (matches graph.pagerank).

    nodes: optional DataFrame(id) of all papers (so isolated papers get a score).
    Returns DataFrame(id, pagerank) summing to 1."""
    from pyspark.sql import functions as F
    e = edges.dropDuplicates(["src", "dst"]).filter("src != dst").cache()
    if nodes is None:
        nodes = e.select(F.col("src").alias("id")).union(e.select(F.col("dst").alias("id"))).distinct()
    nodes = nodes.distinct().cache()
    n = nodes.count()
    out_d = e.groupBy("src").agg(F.count("*").alias("od"))
    links = e.join(out_d, "src").select("src", "dst", (1.0 / F.col("od")).alias("w")).cache()
    dangling_ids = nodes.join(out_d.withColumnRenamed("src", "id"), "id", "left_anti").cache()
    ranks = nodes.withColumn("pr", F.lit(1.0 / n))
    for _ in range(iters):
        dmass = ranks.join(dangling_ids, "id").agg(F.sum("pr")).collect()[0][0] or 0.0
        contrib = (links.join(ranks.withColumnRenamed("id", "src"), "src")
                   .select("dst", (F.col("pr") * F.col("w")).alias("c"))
                   .groupBy("dst").agg(F.sum("c").alias("s")).withColumnRenamed("dst", "id"))
        new = (nodes.join(contrib, "id", "left").fillna(0.0, ["s"])
               .select("id", (F.lit(alpha) * (F.col("s") + F.lit(dmass / n)) + F.lit((1 - alpha) / n)).alias("pr")))
        new = new.localCheckpoint(eager=True)       # truncate lineage: otherwise the plan grows every iteration
        delta = (new.withColumnRenamed("pr", "p2").join(ranks, "id")
                 .agg(F.sum(F.abs(F.col("p2") - F.col("pr")))).collect()[0][0])
        ranks = new
        if delta < tol:
            break
    return ranks.withColumnRenamed("pr", "pagerank")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Spark degrees + PageRank over an edge parquet/csv")
    ap.add_argument("--edges", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=30); ap.add_argument("--master", default="local[*]")
    a = ap.parse_args(argv)
    spark = get_spark(master=a.master)
    e = spark.read.parquet(a.edges) if a.edges.endswith(".parquet") else spark.read.csv(a.edges, header=True, inferSchema=True)
    pr = pagerank(spark, e, iters=a.iters)
    deg = degrees(e)
    pr.join(deg, "id", "left").write.mode("overwrite").parquet(a.out)


if __name__ == "__main__":
    main()
