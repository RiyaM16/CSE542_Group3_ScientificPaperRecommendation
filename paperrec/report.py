"""Plots + RESULTS.md generation."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import FEATURES

PAL = {"random": "#bbbbbb", "citation_count": "#999999", "pagerank": "#777777", "bm25": "#E69F00",
       "tfidf": "#D55E00", "embedding_only": "#0072B2", "graph_only": "#009E73", "hybrid_rrf": "#CC79A7",
       "hybrid_lr": "#56B4E9", "hybrid_linear": "#000000"}


def _style():
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "figure.dpi": 130, "font.size": 9})


def make_all(out: Path, cfg, results: pd.DataFrame, weights, lr_weights, summary):
    _style()
    fig_dir = out / "figures"; fig_dir.mkdir(exist_ok=True)
    ks = sorted(results.k_seeds.unique())

    # 1. NDCG@10 vs number of seeds
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m, g in results.groupby("method"):
        g = g.sort_values("k_seeds")
        ax.plot(g.k_seeds, g["NDCG@10"], marker="o", label=m, color=PAL.get(m),
                lw=2.4 if m == "hybrid_linear" else 1.4)
    ax.set_xlabel("seed papers revealed (reading history size)"); ax.set_ylabel("NDCG@10")
    ax.set_xticks(ks); ax.set_title("Test NDCG@10 (temporally held-out queries)")
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(fig_dir / "ndcg_vs_seeds.png"); plt.close(fig)

    # 2. metrics bar at main_k
    k = cfg["protocol"]["main_k"]
    g = results[results.k_seeds == k].set_index("method")
    order = [m for m in ["random", "citation_count", "pagerank", "bm25", "tfidf", "embedding_only", "graph_only",
                         "hybrid_rrf", "hybrid_lr", "hybrid_linear"] if m in g.index]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.27
    for i, met in enumerate(["NDCG@10", "MAP@10", "Recall@10"]):
        ax.bar(np.arange(len(order)) + (i - 1) * w, g.loc[order, met], w, label=met)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha="right")
    ax.legend(frameon=False); ax.set_title(f"All methods, k={k} seeds")
    fig.tight_layout(); fig.savefig(fig_dir / "methods_bar.png"); plt.close(fig)

    # 3. ablations
    ab = pd.read_csv(out / "ablation_features.csv")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(ab.variant[::-1], ab["NDCG@10"][::-1], color=["#000000" if v.startswith("full") else "#56B4E9" for v in ab.variant[::-1]])
    ax.set_xlabel("NDCG@10"); ax.set_title("Ablations (re-tuned on validation)")
    fig.tight_layout(); fig.savefig(fig_dir / "ablations.png"); plt.close(fig)

    # 4. stage-1 K sweep
    ks1 = pd.read_csv(out / "ablation_stage1_k.csv")
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.plot(ks1.stage1_k, ks1.stage1_candidate_recall, marker="o", label="stage-1 candidate recall (ceiling)")
    ax.plot(ks1.stage1_k, ks1["NDCG@10"], marker="s", label="final NDCG@10")
    ax.set_xscale("log"); ax.set_xlabel("stage-1 K (dense candidates)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(fig_dir / "stage1_k.png"); plt.close(fig)

    # 5. tuned weights heatmap
    W = np.array([weights[k_] for k_ in ks])
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    im = ax.imshow(W, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels(FEATURES); ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([f"k={k_}" for k_ in ks]); ax.grid(False); plt.colorbar(im, ax=ax)
    ax.set_title("Tuned stage-2 weights (z-scored features)")
    fig.tight_layout(); fig.savefig(fig_dir / "weights.png"); plt.close(fig)

    # 6. cold-start slice
    sl = pd.read_csv(out / "slices_cold_start.csv").set_index("method")
    sel = [m for m in ["citation_count", "tfidf", "embedding_only", "graph_only", "hybrid_linear"] if m in sl.index]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, col in enumerate(["Recall@10_popular_targets", "Recall@10_cold_targets", "Recall@10_recent_targets"]):
        ax.bar(np.arange(len(sel)) + (i - 1) * 0.27, sl.loc[sel, col], 0.27, label=col.replace("Recall@10_", ""))
    ax.set_xticks(range(len(sel))); ax.set_xticklabels(sel, rotation=20); ax.set_ylabel("Recall@10")
    ax.legend(frameon=False); ax.set_title("Recall@10 by target type (cold = rarely cited)")
    fig.tight_layout(); fig.savefig(fig_dir / "cold_start.png"); plt.close(fig)

    # 7. temporal drift
    yr = pd.read_csv(out / "slices_query_year.csv")
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for m, g_ in yr.groupby("method"):
        ax.plot(g_.query_year, g_["NDCG@10"], marker="o", label=m, color=PAL.get(m))
    ax.set_xticks(sorted(yr.query_year.unique())); ax.legend(frameon=False, fontsize=7)
    ax.set_title("NDCG@10 by query year (pool frozen at cutoff)")
    fig.tight_layout(); fig.savefig(fig_dir / "temporal_drift.png"); plt.close(fig)

    _results_md(out, cfg, results, summary)


def _fmt(df, cols=None, nd=4):
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda x: f"{x:.{nd}f}")
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))


def _results_md(out, cfg, results, summary):
    k = cfg["protocol"]["main_k"]
    sig = pd.read_csv(out / "significance.csv")
    sig_main = sig[(sig.k_seeds == k) & (sig.metric == "NDCG@10")][["method", "vs", "mean_diff", "ci_lo", "ci_hi", "p_boot", "wilcoxon_p"]]
    lines = [f"# Results — {summary['dataset']['source']} (auto-generated)\n",
             f"Papers: {summary['dataset']['n_papers']:,} · edges: {summary['dataset']['n_edges']:,} · "
             f"val pool/queries: {summary['val']['pool']:,}/{summary['val']['queries']} · "
             f"test pool/queries: {summary['test']['pool']:,}/{summary['test']['queries']} · "
             f"avg hidden targets/query: {summary['test']['avg_targets']:.1f}\n",
             "All numbers are on **temporally held-out test queries**; relevance labels (citation edges of the query paper) are not in the snapshot.\n",
             f"## Main results (k = {k} seed papers)\n",
             _fmt(results[results.k_seeds == k].drop(columns="k_seeds").round(4)),
             "\n## NDCG@10 by number of seed papers (k = 0 is pure cold start)\n",
             _fmt(results.pivot(index="method", columns="k_seeds", values="NDCG@10").reset_index().round(4)),
             f"\n## Significance: hybrid vs best non-hybrid baseline (NDCG@10, k={k}; paired bootstrap 95% CI)\n",
             _fmt(sig_main.round(5), nd=5),
             "\n## Feature-group ablations (k={})\n".format(k), _fmt(pd.read_csv(out / "ablation_features.csv").round(4)),
             "\n## Stage-1 candidate pool size\n", _fmt(pd.read_csv(out / "ablation_stage1_k.csv").round(4)),
             "\n## Cold-start slices (k={})\n".format(k), _fmt(pd.read_csv(out / "slices_cold_start.csv").round(4)),
             f"\n(share of test targets that are 'cold': {summary['test']['cold_target_share']:.1%})\n",
             "\n## Efficiency\n", f"```\n{summary['stage1_latency']}\n{summary['timings_s']}\n```",
             "\n## Leakage audit\n", f"```\n{summary['leakage_audit']}\n```",
             "\n## Embedding / graph diagnostics\n", f"```\n{summary['embedding_report']}\n{summary['graph_report']}\n```",
             "\n## Error analysis\n", f"```\n{summary['error_analysis']}\n```",
             "\nFigures: `figures/*.png`; case studies: `case_studies.md`.\n"]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
