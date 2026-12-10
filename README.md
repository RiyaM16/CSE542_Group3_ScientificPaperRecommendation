# Scientific Paper Recommendation (CSE 542, Group 3)

`paperrec` compares lexical, semantic, graph and hybrid recommenders for scientific papers under a **temporal hold-out**. A recommender sees only papers and citations up to a cutoff year. Queries are papers published after it, and their hidden references are the relevance labels.

Final project for AMS 560.01 / CSE 542.01, Big Data Systems, Algorithms and Networks, Fall 2026.

**Group 3:** Nohin Sabu, Riya Menon, Kartik Pagey, Saket Lad

**Hypothesis:** graph features help when citation history exists, while semantic retrieval is more robust for sparsely cited or recent papers. The contribution is a controlled, temporally valid comparison of methods; combining text and citations is not itself claimed as new.

**Headline result** (ogbn-arxiv, 500 test queries, 3 seed papers): the linear hybrid reaches NDCG@10 = **0.4015**, against 0.2902 for the best single-signal baseline (personalised PageRank). The paired bootstrap difference is +0.111, 95% CI [0.094, 0.129]. It does **not** win on rarely cited targets (see [Negative results](#negative-results)).

---

## 1. Repository and frozen version

| Item | Value |
|---|---|
| Repository | https://github.com/RiyaM16/CSE542_Group3_ScientificPaperRecommendation |
| Code commit | `bb6566e9cb3d55e935a98e08a7da16356150a764` |
| Release tag | `v1.0` |
| Package version | `paperrec` 1.0.0 (`pyproject.toml`) |

```bash
git clone https://github.com/RiyaM16/CSE542_Group3_ScientificPaperRecommendation.git
cd CSE542_Group3_ScientificPaperRecommendation
git checkout v1.0
```

### Layout

```
configs/                 smoke.yaml, synthetic.yaml, ogbn_arxiv.yaml
paperrec/
  experiment.py          end-to-end driver (entry point)
  config.py              YAML loading and overrides
  data/                  Corpus schema, loaders, synthetic generator
  protocol.py            temporal snapshots, queries, leakage audit
  text.py                TF-IDF and BM25
  embed.py               LSA / Sentence-BERT encoders, FAISS index
  graph.py               PageRank, personalised PageRank, graph statistics
  features.py            candidate generation and 9 reranking features
  recommenders/          baselines.py, hybrid.py
  metrics.py, stats.py   ranking metrics, bootstrap and Wilcoxon tests
  diagnostics.py         embedding agreement, graph report, latency
  report.py              figures and RESULTS.md
  app/                   Flask web UI and JSON API
  spark_graph.py         optional PySpark degrees and PageRank
scripts/                 scale benchmark, Spark check, Semantic Scholar fetcher
tests/                   pytest suite
full/                    ogbn-arxiv results, 500 queries (headline numbers), neighbour ratings
results/ogbn_arxiv/      ogbn-arxiv results, 50 queries (pilot run)
results/synthetic/       synthetic results, 1500 queries
results/scale_benchmark.json
sci_paper_recsys.ipynb   Google Colab driver for the ogbn-arxiv runs
```

## 2. Architecture and execution path

```mermaid
flowchart TD
  A[Config YAML] --> B[load_corpus: synthetic / jsonl / ogbn_arxiv]
  B --> C[Validation snapshot: papers up to train_cutoff]
  C --> D[Tune linear weights, fit logistic regression, tune ablations]
  D --> E[Test snapshot: papers up to val_cutoff]
  E --> F[Leakage audit and diagnostics]
  F --> G[Evaluate 10 methods with 0 to 3 seed papers]
  G --> H[Significance, slices, ablations, error analysis]
  H --> I[CSV, JSON, figures, RESULTS.md]
```

Entry point: `python -m paperrec.experiment --config <file>`, which calls `run()` in `paperrec/experiment.py`.

1. **Load.** `data/loaders.py::load_corpus` returns a `Corpus` sorted by year.
2. **Snapshot.** `protocol.py::Snapshot` keeps papers with year ≤ cutoff and only edges with both ends in that set. TF-IDF, BM25 and LSA are fitted on those papers only. Sentence-BERT is pretrained and not fine-tuned.
3. **Queries.** `build_queries` takes later papers with at least 5 in-pool references. Three are shuffled into "seeds" (a simulated reading history) and the rest are targets.
4. **Audit.** `audit_snapshot` runs 10 no-leakage checks on each split. The run stops if any check fails.
5. **Stage 1, candidates.** `features.py::build_candidates` takes the FAISS top-K papers. When seeds exist, it adds their citation neighbours and the top personalised PageRank nodes.
6. **Stage 2, reranking.** Each candidate gets 9 features, standardised per query:

| Feature | Meaning |
|---|---|
| `sem` | embedding cosine similarity |
| `lex` | TF-IDF cosine similarity |
| `pr` | log global PageRank |
| `indeg` | log citation count |
| `ppr` | log personalised PageRank from seeds |
| `cocit` | co-citation similarity to seeds |
| `coupl` | bibliographic coupling to seeds |
| `direct` | share of seeds directly linked |
| `age` | log years between query and candidate |

7. **Scorers** (`recommenders/hybrid.py`):
   - `hybrid_linear`: weighted sum, tuned for validation NDCG@10 by random search and coordinate ascent.
   - `hybrid_lr`: class-balanced logistic regression.
   - `hybrid_rrf`: reciprocal rank fusion of `sem`, `ppr` and `pr` (no training).
8. **Baselines** (`recommenders/baselines.py`): `random`, `citation_count`, `pagerank`, `bm25`, `tfidf`, `embedding_only`, `graph_only`.

Design choices visible in the code:

- Graphs are SciPy sparse matrices.
- Personalised PageRank runs in batches of 128 queries, to avoid a dense queries-by-papers matrix.
- Real data uses an approximate HNSW index. Synthetic data uses an exact flat index.

## 3. Environment and dependencies

Python **3.10 or newer**.

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-optional.txt   # needed for ogbn-arxiv (sentence-transformers) and Spark
```

| Package | Minimum version | Used for |
|---|---|---|
| numpy / scipy | 1.26 / 1.11 | arrays, sparse graphs, Wilcoxon test |
| pandas | 2.2.3 | tables |
| scikit-learn | 1.3 | TF-IDF, SVD, logistic regression |
| faiss-cpu | 1.7.4 | vector search |
| matplotlib | 3.7 | figures |
| pyyaml / flask | 6.0 / 3.0 | configs, web app |
| pytest / networkx | 8.0 / 3.0 | tests |
| requests | 2.31 | Semantic Scholar script |
| sentence-transformers | 2.7 | optional, real-data embeddings |
| pyspark (plus a Java runtime) | 3.5 | optional, Spark path |

These are lower bounds, not pinned versions.

**Committed results:** the repository does not record the hardware or exact package versions used to produce them.

**Test environment** (December 9, 2026): Windows 11 (10.0.26300), AMD64 Family 25 Model 68 (AuthenticAMD), 16 logical cores, Python 3.14.2. This machine was used to run the tests and the Spark check, not to produce the committed results. The Spark check also used Java 17 (Microsoft OpenJDK), `pyspark==4.3.0` and `py4j==0.10.9.9`.

<details>
<summary>pip freeze of the test environment</summary>

```
blinker==1.9.0
certifi==2026.11.20
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
colorama==0.4.6
contourpy==1.4.0
cycler==0.12.1
faiss-cpu==1.16.1
Flask==3.1.3
fonttools==4.69.1
idna==3.21
iniconfig==2.3.1
itsdangerous==2.2.0
Jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
MarkupSafe==3.0.4
matplotlib==3.11.2
narwhals==2.31.0
networkx==3.7
numpy==2.5.5
packaging==26.4
pandas==3.1.2
pillow==13.0.0
pluggy==1.7.0
Pygments==2.21.0
pyparsing==3.3.3
pytest==9.2.0
python-dateutil==4.0.0
PyYAML==6.0.4
requests==2.34.2
scikit-learn==1.10.0
scipy==1.18.1
threadpoolctl==3.8.0
tzdata==2026.6
urllib3==2.8.0
Werkzeug==3.1.9
```

</details>

## 4. Reproduction procedure

### 4.1 Quick check

```bash
make test     # unit and integration tests
make smoke    # 3,000 synthetic papers, output in results/smoke/
```

Without `make`, use `python -m pytest -q` and `python -m paperrec.experiment --config configs/smoke.yaml`.

### 4.2 Synthetic experiment (no downloads)

```bash
make experiment    # writes results/synthetic/
```

20,000 papers and 221,037 edges. The committed log (`results/synthetic/run.log`) spans about 17 minutes. This overwrites the committed results.

### Real data

ogbn-arxiv has 169,343 papers and 1,166,243 citation edges. Download it (this is not committed to the repository):

```bash
mkdir -p data/ogbn_arxiv && cd data/ogbn_arxiv
curl -LO https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip
curl -LO https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz
unzip arxiv.zip
cd ../..
```

```bash
# Headline run, 500 queries per split (compare with full/)
python -m paperrec.experiment --config configs/ogbn_arxiv.yaml \
  --set output_dir=results/ogbn_arxiv_full

# Pilot run, 50 queries (overwrites results/ogbn_arxiv/)
python -m paperrec.experiment --config configs/ogbn_arxiv.yaml \
  --set protocol.max_queries=50
```

The stage timings in `full/summary.json` add up to roughly 37 minutes. `make real` runs the 500-query config but writes to `results/ogbn_arxiv/`, replacing the pilot results.

On Colab, use `sci_paper_recsys.ipynb`. Edit `PROJECT_IN_DRIVE` first.

> Known issue: `--set` tries to read any value starting with `t`, `f`, `n`, a digit, `-`, `[` or `{` as JSON. For example, `output_dir=full` fails. Use a path such as `results/...`.

### 4.3 Parameters

| Parameter | Synthetic | ogbn-arxiv |
|---|---|---|
| Train / validation / test end year | 2020 / 2021 / 2024 | 2017 / 2018 / 2020 |
| Max queries per split | 1500 | 500 |
| Encoder | LSA, 128-d | all-MiniLM-L6-v2, 384-d |
| FAISS index | flat | HNSW (M=32, efSearch≥128) |
| Stage-1 K / expansion cap | 1000 / 300 | 1000 / 300 |
| Random weight trials / passes | 120 / 2 | 200 / 3 |
| Bootstrap resamples | 5000 | 10000 |
| PageRank α / PPR α / PPR iterations | 0.85 / 0.5 / 15 | 0.85 / 0.5 / 15 |
| Seeds | run 0, data 0 | run 0 |

Validation queries use random seed `seed+1` and test queries `seed+2`. Timings vary by machine, and small numeric differences are possible across library versions.

### 4.4 Which file backs each table and figure

All paths are inside the run's output folder (`full/` for the headline run).

| Result | Data file | Figure |
|---|---|---|
| Main metrics, all methods | `results_main.csv` | `figures/methods_bar.png` |
| NDCG@10 against seed count | `results_main.csv` | `figures/ndcg_vs_seeds.png` |
| Significance | `significance.csv` | none |
| Feature ablations | `ablation_features.csv` | `figures/ablations.png` |
| Candidate pool size | `ablation_stage1_k.csv` | `figures/stage1_k.png` |
| Cold and recent targets | `slices_cold_start.csv` | `figures/cold_start.png` |
| Query year | `slices_query_year.csv` | `figures/temporal_drift.png` |
| Tuned weights | `summary.json` | `figures/weights.png` |
| Qualitative examples | `case_studies.md` | none |

`RESULTS.md` in each folder collects the tables.

### 4.5 Scale benchmark, Spark and web app

```bash
make scale        # 100k papers, 5M edges; writes results/scale_benchmark.json
make spark-demo   # compares Spark and SciPy PageRank on 5k synthetic papers
make app          # http://127.0.0.1:8000 (synthetic corpus)
```

Spark needs Java 17 or newer. Without `make`, run `python scripts/spark_demo.py`. On Windows PowerShell, first set:

```powershell
$env:PYSPARK_PYTHON = (Get-Command python).Source
$env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON
```

**Spark check result** (December 10, 2026, 5,000 synthetic papers, local mode):

| PageRank implementation | Time | Largest difference |
|---|---|---|
| SciPy | 0.02 s | reference |
| PySpark | 163.93 s | 3.73e-10 |

Spark reproduces the SciPy values but is far slower at this size on one machine. This is a correctness check, not a scaling result. The Spark module is not connected to the experiment pipeline: all reported results use SciPy, and no cluster-scale run was done.

API routes: `GET /api/info`, `GET /api/search?q=`, `GET /api/sample`, `POST /api/recommend` (JSON with `title`, `abstract`, `seeds`, `method`, `n`). The app reads tuned weights from `<output_dir>/summary.json`.

## 5. Results summary

ogbn-arxiv, 500 test queries, 3 seeds (`full/results_main.csv`):

| Method | NDCG@10 | MAP@10 | Recall@10 | ms/query |
|---|---|---|---|---|
| citation_count | 0.1018 | 0.0515 | 0.0573 | 0.04 |
| bm25 | 0.1791 | 0.0981 | 0.1325 | 6.5 |
| embedding_only | 0.1853 | 0.0999 | 0.1426 | 3.9 |
| graph_only | 0.2902 | 0.1761 | 0.2227 | 29.7 |
| hybrid_rrf | 0.3089 | 0.1858 | 0.2432 | 49.8 |
| hybrid_lr | 0.3991 | 0.2602 | 0.3152 | 48.9 |
| hybrid_linear | 0.4015 | 0.2621 | 0.3162 | 48.9 |

Removing the proximity features causes the largest drop (0.4015 to 0.3179).

With no seeds, `hybrid_linear` reaches NDCG@10 = 0.299, against 0.177 for `embedding_only` and 0.029 for `graph_only`.

On the real corpus, HNSW retrieval over 120,740 papers had a p95 latency of 4.8 ms. Citation agreement among embedding neighbours was 0.413, against 0.015 for random papers (200 probe papers, 10 neighbours each). The full table with all 10 methods is in `full/RESULTS.md`.

The scale benchmark measured FAISS top-1000 p95 latency of 21.3 ms (flat) and 3.7 ms (HNSW, recall 0.906 against exact). Personalised PageRank cost about 129 ms per query (16.6 s for a batch of 128). The benchmark uses random synthetic vectors and edges, so it measures system cost only.

### Hypothesis outcome

- **Graph signals with history: supported.** `graph_only` rises from NDCG@10 0.029 with no seeds to 0.290 with three.
- **Semantic robustness on cold targets: supported.** `embedding_only` Recall@10 is 0.227, against 0.106 for `graph_only`.
- **Recent targets: mixed.** `embedding_only` (0.159) beats `graph_only` (0.125), but `hybrid_linear` is higher than both (0.233).

### Changes from the proposal

- The proposal targeted 100k papers and about 5M citation edges. Accuracy is evaluated on ogbn-arxiv (169,343 papers, 1,166,243 edges). The 100k / 5M size is covered only by the synthetic systems benchmark.
- BM25, PageRank and random were added to the four proposed baselines.
- The proposed manual verification of embedding neighbours was done with one human score sheet (below).

### Embedding neighbour check

A human score sheet (Group 3) rated the 5 nearest neighbours of each of 25 probe papers from 1 to 5, using titles only. The mean was **3.96 / 5**, and 16 of 25 papers scored 4 or higher. Scores are in `full/embedding_human_check.json`. No metric or model uses them.

### Negative results

- On cold targets (cited at most twice), `hybrid_linear` Recall@10 is 0.151, below `embedding_only` and `tfidf` (both 0.227).
- With no seeds, `graph_only` falls to NDCG@10 = 0.029.
- `hybrid_rrf` is only +0.019 above `graph_only`.
- Removing the semantic feature changes NDCG@10 very little (0.4015 to 0.3965).
- On synthetic data every method scores below 0.05 NDCG@10.

### Limitations

- Citations stand in for user relevance, and seeds simulate a reading history. There is no user study.
- Only one real dataset (computer science arXiv) and one run seed were evaluated.
- The pretrained encoder may have been trained on text newer than the cutoff.
- The comparison baseline in the significance test is chosen by its test score. No multiple-comparison correction is applied, and the two trained hybrids are not tested against each other.
- Slice tables pool all targets, while the main table averages per query, so their Recall@10 values differ.
- The "no graph expansion" and stage-1 K ablations reuse the full model's weights. The feature ablations are re-tuned.
- Synthetic data encodes the generator's own assumptions. It validates the code, not the research claim.

### Unfinished work

- A second independent human rating, and human inter-rater agreement, were not collected.
- `scripts/fetch_semantic_scholar.py` is marked in its own docstring as never executed.
- Code comments mention `docs/PROTOCOL.md`, which is not in the repository. Section 2 describes the protocol.

## 6. Verification and ownership

### Verification built into the code

| Check | Where |
|---|---|
| No-leakage audit, with tests that deliberately inject leaks | `protocol.py`, `tests/test_protocol.py` |
| PageRank and personalised PageRank against NetworkX | `tests/test_graph.py` |
| Metrics against hand-computed values | `tests/test_metrics.py` |
| Loaders, including an ogbn-arxiv fixture | `tests/test_data.py` |
| Recommenders, features and tuning | `tests/test_models.py` |
| Statistics, Flask app, Spark against SciPy | `tests/test_stats_and_app.py` |

The committed 500-query summary reports all 10 leakage checks passing on both splits.

The mid-term report (October 27, 2026) recorded 41 tests passing and 1 skipped. The frozen version defines 42 test functions.

**Latest test run** (Nohin Sabu, December 10, 2026, environment in section 3, with Spark installed):

```
> python -m pytest -q
42 passed, 7 warnings in 199.20s
```

The warnings come from the Spark test (PyArrow not installed, and a pandas deprecation). An earlier run without PySpark gave 41 passed, 1 skipped.

### Ownership

Assignments as planned in the project proposal and mid-term report:

| Member | Assigned work | Main code |
|---|---|---|
| Saket Lad | Data collection, citation graphs, OGB temporal snapshot checks | `data/`, `protocol.py` |
| Nohin Sabu | Graph statistics and algorithms; real-data reruns (with Kartik) | `graph.py`, `diagnostics.py` |
| Riya Menon | Embeddings, FAISS and HNSW indexing | `embed.py` |
| Kartik Pagey | Baselines, evaluation; real-data reruns (with Nohin) | `recommenders/baselines.py`, `metrics.py`, `stats.py`, `report.py` |
| All members | Hybrid system, error analysis, case studies, interface, reproducibility | `features.py`, `recommenders/hybrid.py`, `experiment.py`, `app/` |

Verification is by the automated tests above. No separate per-member review is recorded.

**Third-party work:** the libraries listed in section 3, the [OGB ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv) dataset, and the pretrained `sentence-transformers/all-MiniLM-L6-v2` model.
