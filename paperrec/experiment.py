"""End-to-end experiment: data -> temporal snapshots -> tuning (val) -> evaluation (test)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import diagnostics as D
from . import metrics as M
from . import stats as ST
from .config import load_config
from .data.loaders import load_corpus
from .features import FEATURES, GROUPS
from .protocol import Snapshot, audit_snapshot, build_queries
from .recommenders import baselines as B
from .recommenders.hybrid import HybridRec, fit_lr, tune_weights

BASELINES = ["citation_count", "bm25", "tfidf", "embedding_only", "graph_only"]
HYBRIDS = ["hybrid_rrf", "hybrid_lr", "hybrid_linear"]
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def run(cfg: dict) -> dict:
    out = Path(cfg["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    P, H = cfg["protocol"], cfg["hybrid"]
    ks = P["seed_counts"]; main_k = P["main_k"]; topn = cfg["eval"]["topn"]
    timings = {}

    t = time.time(); corpus = load_corpus(cfg["data"]); timings["load_data_s"] = time.time() - t
    log(f"corpus: {len(corpus)} papers, {corpus.n_edges} edges, years {corpus.years.min()}-{corpus.years.max()}")

    # ------------------------------------------------------------------ snapshots
    t = time.time(); val_snap = Snapshot(corpus, P["train_cutoff"], cfg); timings["build_val_snapshot_s"] = time.time() - t
    val_q = build_queries(corpus, val_snap, P["train_cutoff"], P["val_cutoff"], cfg, seed_offset=1)
    val_pool, val_queries_n = val_snap.m, len(val_q)
    val_audit = audit_snapshot(corpus, val_snap, val_q, P["max_seeds"])
    assert all(val_audit.values()), f"LEAKAGE AUDIT FAILED: {val_audit}"

    # ------------------------------------------------------------------ tune on validation
    cfg_tune = dict(cfg)
    val_h = HybridRec(val_snap, cfg, "linear")
    weights, lr_weights, val_scores, ablation_w = {}, {}, {}, {}
    full_mask = np.ones(len(FEATURES), dtype=bool)
    t = time.time()
    for k in ks:
        cs = val_h.candidate_set(val_q, k)
        w, s = tune_weights(cs, full_mask, seed=cfg["seed"], n_random=H["tune_random"], passes=H["tune_passes"])
        weights[k], val_scores[k] = w, s
        lr_weights[k] = fit_lr(cs, full_mask)
        log(f"tuned k={k}: val NDCG@10={s:.4f} stage1_recall={cs.stage1_recall:.3f} w={ {f: round(float(x), 2) for f, x in zip(FEATURES, w)} }")
    # feature-group ablations (re-tuned) at main_k
    cs_main = val_h.candidate_set(val_q, main_k)
    for g, feats in list(GROUPS.items()):
        mask = np.array([f not in feats for f in FEATURES])
        w, s = tune_weights(cs_main, mask, seed=cfg["seed"], n_random=H["tune_random"], passes=H["tune_passes"])
        ablation_w[g] = w
        log(f"ablation -{g}: val NDCG@10={s:.4f}")
    timings["tuning_s"] = time.time() - t

    # Release validation-side models before constructing the larger test snapshot.
    del cs, cs_main, val_h, val_snap, val_q
    t = time.time(); test_snap = Snapshot(corpus, P["val_cutoff"], cfg); timings["build_test_snapshot_s"] = time.time() - t
    test_q = build_queries(corpus, test_snap, P["val_cutoff"], P["test_end"], cfg, seed_offset=2)
    log(f"val: pool={val_pool} queries={val_queries_n} | test: pool={test_snap.m} queries={len(test_q)}")
    test_audit = audit_snapshot(corpus, test_snap, test_q, P["max_seeds"])
    audit = {"val": val_audit, "test": test_audit}
    assert all(all(v.values()) for v in audit.values()), f"LEAKAGE AUDIT FAILED: {audit}"
    log("leakage audit passed:", {k: sum(v.values()) for k, v in audit.items()}, "checks each")

    # ------------------------------------------------------------------ diagnostics
    emb_rep, emb_manual = D.embedding_report(test_snap, corpus)
    graph_rep = D.graph_report(test_snap)
    lat = D.stage1_latency(test_snap, k=min(H["stage1_k"], test_snap.m))
    log("embedding agreement:", emb_rep, "| stage-1 latency:", lat)

    # ------------------------------------------------------------------ test evaluation
    recs = {
        "random": B.RandomRec(test_snap), "citation_count": B.CitationCountRec(test_snap),
        "pagerank": B.PageRankRec(test_snap), "bm25": B.BM25Rec(test_snap), "tfidf": B.TfidfRec(test_snap),
        "embedding_only": B.EmbeddingRec(test_snap), "graph_only": B.GraphOnlyRec(test_snap),
        "hybrid_rrf": HybridRec(test_snap, cfg, "rrf", name="hybrid_rrf"),
        "hybrid_lr": HybridRec(test_snap, cfg, "lr", lr_weights, name="hybrid_lr"),
        "hybrid_linear": HybridRec(test_snap, cfg, "linear", weights, name="hybrid_linear"),
    }
    # candidate sets are shared by the three hybrid scorers
    shared = recs["hybrid_linear"]
    for n in ("hybrid_rrf", "hybrid_lr"):
        recs[n]._cache = shared._cache
    targets = [q.targets for q in test_q]
    n_targets = np.array([len(t) for t in targets])
    ranked_store, perq = {}, {}
    rows = []
    t_eval = time.time()
    cand_build_s = {}
    for k in ks:                       # stage-1 + feature extraction cost, amortised into hybrid latency
        t0 = time.time(); shared.candidate_set(test_q, k); cand_build_s[k] = time.time() - t0
    timings["hybrid_candidate_build_s"] = cand_build_s
    for k in ks:
        for name, rec in recs.items():
            t0 = time.time()
            ranked = rec.recommend(test_q, k, topn)
            dt = time.time() - t0
            ranked_store[(name, k)] = ranked
            pm = M.per_query_metrics(ranked, targets)
            perq[(name, k)] = pm
            dt_total = dt + (cand_build_s[k] if name.startswith("hybrid") else 0.0)
            row = {"method": name, "k_seeds": k, "ms_per_query": 1000 * dt_total / len(test_q)}
            for mname, v in pm.items():
                row[mname] = v.mean()
            row["Coverage@10"] = M.coverage(ranked, test_snap.m)
            row["Novelty@10"] = M.novelty(ranked, test_snap.indeg)
            rows.append(row)
        log(f"evaluated k={k}")
    timings["evaluation_s"] = time.time() - t_eval
    results = pd.DataFrame(rows)
    results.to_csv(out / "results_main.csv", index=False)

    # ------------------------------------------------------------------ significance
    sig_rows = []
    nonhyb = BASELINES
    for k in ks:
        best_b = max(nonhyb, key=lambda n: perq[(n, k)]["NDCG@10"].mean())
        for hn in HYBRIDS:
            for met in ("NDCG@10", "MAP@10", "Recall@10"):
                a, b = perq[(hn, k)][met], perq[(best_b, k)][met]
                r = ST.paired_bootstrap(a, b, n_boot=cfg["eval"]["n_boot"], seed=cfg["seed"])
                r.update(method=hn, vs=best_b, k_seeds=k, metric=met, wilcoxon_p=ST.wilcoxon(a, b))
                sig_rows.append(r)
    pd.DataFrame(sig_rows).to_csv(out / "significance.csv", index=False)

    # ------------------------------------------------------------------ slices (main_k)
    ind = test_snap.indeg
    cold = lambda x: ind[x] <= P["cold_indegree"]
    recent = lambda x: test_snap.years[x] >= test_snap.cutoff - P["recent_years"] + 1
    slices = []
    for name in list(recs):
        r = ranked_store[(name, main_k)]
        slices.append({"method": name,
                       "Recall@10_all": M.sliced_recall(r, targets, lambda x: True),
                       "Recall@10_cold_targets": M.sliced_recall(r, targets, cold),
                       "Recall@10_recent_targets": M.sliced_recall(r, targets, recent),
                       "Recall@10_popular_targets": M.sliced_recall(r, targets, lambda x: not cold(x))})
    pd.DataFrame(slices).to_csv(out / "slices_cold_start.csv", index=False)
    cold_share = float(np.mean([cold(x) for t in targets for x in t]))

    # query-year drift slice (pool frozen at cutoff; later queries are further from the pool)
    qy = np.array([q.year for q in test_q])
    yr_rows = []
    for name in ("embedding_only", "graph_only", "hybrid_linear"):
        for y in sorted(set(qy)):
            msk = qy == y
            yr_rows.append({"method": name, "query_year": int(y), "n": int(msk.sum()),
                            "NDCG@10": float(perq[(name, main_k)]["NDCG@10"][msk].mean())})
    pd.DataFrame(yr_rows).to_csv(out / "slices_query_year.csv", index=False)

    # ------------------------------------------------------------------ ablations (main_k)
    abl = []
    full = perq[("hybrid_linear", main_k)]
    abl.append({"variant": "full hybrid (linear)", "NDCG@10": full["NDCG@10"].mean(), "MAP@10": full["MAP@10"].mean(),
                "Recall@10": full["Recall@10"].mean()})
    cs_test = shared.candidate_set(test_q, main_k)
    for g, w in ablation_w.items():
        rr = HybridRec(test_snap, cfg, "linear", {main_k: w}, name=f"-{g}")
        rr._cache = shared._cache
        pm = M.per_query_metrics(rr.recommend(test_q, main_k, topn), targets)
        abl.append({"variant": f"- {g}", "NDCG@10": pm["NDCG@10"].mean(), "MAP@10": pm["MAP@10"].mean(),
                    "Recall@10": pm["Recall@10"].mean()})
    # stage-1 candidate pool size (weights frozen) and graph expansion on/off
    ksweep = []
    for K in H["k_sweep"]:
        c2 = json.loads(json.dumps(cfg)); c2["hybrid"]["stage1_k"] = min(K, test_snap.m)
        rr = HybridRec(test_snap, c2, "linear", weights, name=f"K={K}")
        pm = M.per_query_metrics(rr.recommend(test_q, main_k, topn), targets)
        cs = rr.candidate_set(test_q, main_k)
        ksweep.append({"stage1_k": K, "stage1_candidate_recall": cs.stage1_recall,
                       "NDCG@10": pm["NDCG@10"].mean(), "Recall@10": pm["Recall@10"].mean(),
                       "mean_candidates": float(cs.valid.sum(1).mean())})
    pd.DataFrame(ksweep).to_csv(out / "ablation_stage1_k.csv", index=False)
    c2 = json.loads(json.dumps(cfg)); c2["hybrid"]["graph_expansion"] = False
    rr = HybridRec(test_snap, c2, "linear", weights, name="no_expansion")
    pm = M.per_query_metrics(rr.recommend(test_q, main_k, topn), targets)
    abl.append({"variant": "- graph candidate expansion", "NDCG@10": pm["NDCG@10"].mean(),
                "MAP@10": pm["MAP@10"].mean(), "Recall@10": pm["Recall@10"].mean()})
    pd.DataFrame(abl).to_csv(out / "ablation_features.csv", index=False)

    # ------------------------------------------------------------------ error analysis + case studies
    err = error_analysis(test_q, perq, ranked_store, cs_test, main_k)
    cases = case_studies(corpus, test_snap, test_q, ranked_store, main_k, cfg["seed"])

    # ------------------------------------------------------------------ persist
    summary = {
        "dataset": {"source": corpus.meta.get("source"), "n_papers": len(corpus), "n_edges": corpus.n_edges},
        "protocol": P, "val": {"pool": val_pool, "queries": val_queries_n},
        "test": {"pool": test_snap.m, "queries": len(test_q), "avg_targets": float(n_targets.mean()),
                 "cold_target_share": cold_share},
        "leakage_audit": audit, "embedding_report": emb_rep, "graph_report": graph_rep,
        "stage1_latency": lat, "timings_s": timings,
        "tuned_weights": {str(k): {f: round(float(x), 4) for f, x in zip(FEATURES, w)} for k, w in weights.items()},
        "lr_weights": {str(k): {f: round(float(x), 4) for f, x in zip(FEATURES, w)} for k, w in lr_weights.items()},
        "val_ndcg10": {str(k): v for k, v in val_scores.items()},
        "stage1_candidate_recall_test": cs_test.stage1_recall,
        "error_analysis": err,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json), encoding="utf-8")
    (out / "embedding_manual_check.json").write_text(json.dumps(emb_manual, indent=2), encoding="utf-8")
    (out / "case_studies.md").write_text(cases, encoding="utf-8")
    pd.DataFrame({f"{m}|k{k}": v["NDCG@10"] for (m, k), v in perq.items()}).to_csv(out / "per_query_ndcg10.csv", index=False)
    from . import report
    report.make_all(out, cfg, results, weights, lr_weights, summary)
    log("done ->", out)
    return summary


def error_analysis(test_q, perq, ranked_store, cs, k):
    h, e, g = (perq[(n, k)]["NDCG@10"] for n in ("hybrid_linear", "embedding_only", "graph_only"))
    ntar = np.array([len(q.targets) for q in test_q])
    ceiling = cs.labels.sum(1) / np.maximum(ntar, 1)          # share of targets reachable in stage 1
    res = {
        "queries_zero_ndcg": {n: float((perq[(n, k)]["NDCG@10"] == 0).mean()) for n in ("embedding_only", "graph_only", "hybrid_linear")},
        "hybrid_beats_embedding_share": float((h > e).mean()), "embedding_beats_hybrid_share": float((e > h).mean()),
        "hybrid_beats_graph_share": float((h > g).mean()), "graph_beats_hybrid_share": float((g > h).mean()),
        "ndcg_by_num_targets": {}, "ndcg_by_stage1_ceiling": {},
        "queries_with_no_target_in_stage1": float((ceiling == 0).mean()),
    }
    for lo, hi, lab in [(2, 3, "2-3"), (4, 6, "4-6"), (7, 12, "7-12"), (13, 10**6, "13+")]:
        m = (ntar >= lo) & (ntar <= hi)
        if m.any():
            res["ndcg_by_num_targets"][lab] = {"n": int(m.sum()), "hybrid": float(h[m].mean()),
                                               "embedding_only": float(e[m].mean()), "graph_only": float(g[m].mean())}
    for lo, hi, lab in [(0, 0, "none"), (1e-9, 0.5, "<=50%"), (0.5 + 1e-9, 1.01, ">50%")]:
        m = (ceiling >= lo) & (ceiling <= hi)
        if m.any():
            res["ndcg_by_stage1_ceiling"][lab] = {"n": int(m.sum()), "hybrid": float(h[m].mean())}
    return res


def case_studies(corpus, snap, queries, ranked_store, k, seed, n_cases=4):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(queries), min(n_cases, len(queries)), replace=False)
    lines = ["# Case studies (test queries, main seed setting)\n",
             "✓ = true reference of the query paper (hidden label).  Titles of synthetic papers are pseudo-words.\n"]
    for qi in pick:
        q = queries[qi]
        lines.append(f"\n## Query: {corpus.titles[q.idx][:90]}  ({q.year})")
        lines.append("Seeds (known reading history): " + "; ".join(corpus.titles[s][:50] for s in q.seeds(k)))
        lines.append(f"Hidden targets: {len(q.targets)}")
        for name in ("embedding_only", "graph_only", "hybrid_linear"):
            r = ranked_store[(name, k)][qi][:10]
            hits = sum(int(x in q.targets) for x in r)
            lines.append(f"\n**{name}** — {hits}/10 hits")
            for rank, x in enumerate(r, 1):
                if x < 0:
                    continue
                lines.append(f"{rank}. {'✓ ' if x in q.targets else ''}{corpus.titles[x][:60]} "
                             f"({corpus.years[x]}, cited {int(snap.indeg[x])}x)")
    return "\n".join(lines)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="override key=value (dotted), e.g. data.synthetic.n_papers=5000")
    a = ap.parse_args(argv)
    ov = {}
    for kv in a.set:
        key, val = kv.split("=", 1)
        d = ov
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = json.loads(val) if val[:1] in "[{0123456789-tfn" else val
    cfg = load_config(a.config, ov)
    run(cfg)


if __name__ == "__main__":
    main()
