# Results — synthetic (auto-generated)

Papers: 20,000 · edges: 221,037 · val pool/queries: 11,615/1500 · test pool/queries: 13,350/1500 · avg hidden targets/query: 9.1

All numbers are on **temporally held-out test queries**; relevance labels (citation edges of the query paper) are not in the snapshot.

## Main results (k = 3 seed papers)

| method | ms_per_query | NDCG@10 | MAP@10 | Recall@10 | Recall@50 | Recall@100 | MRR | Coverage@10 | Novelty@10 |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.2283 | 0.0006 | 0.0002 | 0.0006 | 0.0034 | 0.0064 | 0.0031 | 0.6729 | 15.2880 |
| citation_count | 0.1790 | 0.0214 | 0.0083 | 0.0171 | 0.0432 | 0.0640 | 0.0654 | 0.0008 | 7.6732 |
| pagerank | 0.1603 | 0.0203 | 0.0078 | 0.0165 | 0.0379 | 0.0532 | 0.0597 | 0.0008 | 7.7176 |
| bm25 | 0.6041 | 0.0182 | 0.0066 | 0.0174 | 0.0784 | 0.1535 | 0.0563 | 0.4788 | 15.2451 |
| tfidf | 0.5826 | 0.0196 | 0.0070 | 0.0187 | 0.0761 | 0.1465 | 0.0585 | 0.4993 | 15.2633 |
| embedding_only | 0.2398 | 0.0193 | 0.0073 | 0.0170 | 0.0801 | 0.1477 | 0.0597 | 0.5878 | 15.2662 |
| graph_only | 2.1516 | 0.0291 | 0.0121 | 0.0241 | 0.0807 | 0.1382 | 0.0873 | 0.3775 | 12.2591 |
| hybrid_rrf | 7.4109 | 0.0443 | 0.0187 | 0.0385 | 0.1147 | 0.1745 | 0.1153 | 0.1706 | 9.8392 |
| hybrid_lr | 7.2416 | 0.0497 | 0.0208 | 0.0431 | 0.1634 | 0.2679 | 0.1304 | 0.2092 | 12.3204 |
| hybrid_linear | 7.2264 | 0.0495 | 0.0209 | 0.0430 | 0.1326 | 0.2106 | 0.1234 | 0.0840 | 9.4052 |

## NDCG@10 by number of seed papers (k = 0 is pure cold start)

| method | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| bm25 | 0.0180 | 0.0180 | 0.0181 | 0.0182 |
| citation_count | 0.0213 | 0.0213 | 0.0214 | 0.0214 |
| embedding_only | 0.0192 | 0.0192 | 0.0193 | 0.0193 |
| graph_only | 0.0202 | 0.0285 | 0.0310 | 0.0291 |
| hybrid_linear | 0.0414 | 0.0445 | 0.0481 | 0.0495 |
| hybrid_lr | 0.0495 | 0.0494 | 0.0485 | 0.0497 |
| hybrid_rrf | 0.0380 | 0.0376 | 0.0443 | 0.0443 |
| pagerank | 0.0202 | 0.0202 | 0.0203 | 0.0203 |
| random | 0.0006 | 0.0006 | 0.0006 | 0.0006 |
| tfidf | 0.0195 | 0.0195 | 0.0196 | 0.0196 |

## Significance: hybrid vs best non-hybrid baseline (NDCG@10, k=3; paired bootstrap 95% CI)

| method | vs | mean_diff | ci_lo | ci_hi | p_boot | wilcoxon_p |
|---|---|---|---|---|---|---|
| hybrid_rrf | graph_only | 0.01519 | 0.01147 | 0.01917 | 0.00000 | 0.00000 |
| hybrid_lr | graph_only | 0.02056 | 0.01510 | 0.02601 | 0.00000 | 0.00000 |
| hybrid_linear | graph_only | 0.02035 | 0.01569 | 0.02505 | 0.00000 | 0.00000 |

## Feature-group ablations (k=3)

| variant | NDCG@10 | MAP@10 | Recall@10 |
|---|---|---|---|
| full hybrid (linear) | 0.0495 | 0.0209 | 0.0430 |
| - semantic | 0.0494 | 0.0212 | 0.0426 |
| - lexical | 0.0491 | 0.0207 | 0.0433 |
| - authority | 0.0423 | 0.0175 | 0.0377 |
| - proximity | 0.0416 | 0.0172 | 0.0374 |
| - recency | 0.0505 | 0.0215 | 0.0437 |
| - graph candidate expansion | 0.0475 | 0.0206 | 0.0413 |

## Stage-1 candidate pool size

| stage1_k | stage1_candidate_recall | NDCG@10 | Recall@10 | mean_candidates |
|---|---|---|---|---|
| 50 | 0.3362 | 0.0483 | 0.0429 | 391.8907 |
| 100 | 0.3726 | 0.0488 | 0.0422 | 430.9833 |
| 300 | 0.4858 | 0.0495 | 0.0431 | 595.5967 |
| 1000 | 0.6992 | 0.0495 | 0.0430 | 1224.5180 |

## Cold-start slices (k=3)

| method | Recall@10_all | Recall@10_cold_targets | Recall@10_recent_targets | Recall@10_popular_targets |
|---|---|---|---|---|
| random | 0.0006 | 0.0009 | 0.0004 | 0.0005 |
| citation_count | 0.0179 | 0.0000 | 0.0000 | 0.0236 |
| pagerank | 0.0173 | 0.0000 | 0.0000 | 0.0228 |
| bm25 | 0.0167 | 0.0176 | 0.0175 | 0.0164 |
| tfidf | 0.0183 | 0.0189 | 0.0193 | 0.0181 |
| embedding_only | 0.0173 | 0.0182 | 0.0188 | 0.0170 |
| graph_only | 0.0237 | 0.0049 | 0.0058 | 0.0297 |
| hybrid_rrf | 0.0379 | 0.0021 | 0.0022 | 0.0493 |
| hybrid_lr | 0.0433 | 0.0006 | 0.0103 | 0.0569 |
| hybrid_linear | 0.0436 | 0.0000 | 0.0000 | 0.0575 |

(share of test targets that are 'cold': 24.2%)


## Efficiency

```
{'index': 'flat', 'n_docs': 13350, 'dim': 128, 'top_k': 1000, 'latency_ms_p50': 0.9900354999956562, 'latency_ms_p95': 1.696513550024292}
{'load_data_s': 30.502713441848755, 'build_val_snapshot_s': 2.883150815963745, 'build_test_snapshot_s': 2.8817615509033203, 'tuning_s': 907.7766032218933, 'hybrid_candidate_build_s': {0: 6.132684230804443, 1: 7.904555797576904, 2: 9.147843837738037, 3: 10.721548080444336}, 'evaluation_s': 62.86351275444031}
```

## Leakage audit

```
{'val': {'pool_years_le_cutoff': True, 'queries_after_cutoff': True, 'queries_not_in_pool': True, 'graph_shape_is_pool': True, 'graph_edge_count_matches_pool_edges': True, 'graph_no_edge_from_future': True, 'graph_no_edge_to_future': True, 'no_query_edges_in_graph': True, 'seeds_targets_disjoint_and_in_pool': True, 'text_models_fit_on_pool_only': True}, 'test': {'pool_years_le_cutoff': True, 'queries_after_cutoff': True, 'queries_not_in_pool': True, 'graph_shape_is_pool': True, 'graph_edge_count_matches_pool_edges': True, 'graph_no_edge_from_future': True, 'graph_no_edge_to_future': True, 'no_query_edges_in_graph': True, 'seeds_targets_disjoint_and_in_pool': True, 'text_models_fit_on_pool_only': True}}
```

## Embedding / graph diagnostics

```
{'probe_papers': 200, 'k': 10, 'neighbour_citation_agreement': 0.4325, 'random_citation_agreement': 0.0865, 'topic_purity_at_k (synthetic only)': 0.9010000000000001}
{'n_nodes': 13350, 'n_edges': 146410, 'in_degree': {'p50': 2.0, 'p90': 25.0, 'p99': 143.0, 'max': 1201.0, 'mean': 10.967041015625}, 'out_degree': {'p50': 9.0, 'p90': 21.0, 'p99': 39.0, 'max': 60.0, 'mean': 10.967041015625}, 'frac_uncited': 0.3155056179775281, 'frac_no_refs': 0.01902621722846442, 'avg_local_clustering': 0.07021332927220093, 'sampled_nodes': 3000, 'top_pagerank_nodes': [79, 224, 101, 228, 214]}
```

## Error analysis

```
{'queries_zero_ndcg': {'embedding_only': 0.8673333333333333, 'graph_only': 0.8233333333333334, 'hybrid_linear': 0.7213333333333334}, 'hybrid_beats_embedding_share': 0.25666666666666665, 'embedding_beats_hybrid_share': 0.08266666666666667, 'hybrid_beats_graph_share': 0.218, 'graph_beats_hybrid_share': 0.10666666666666667, 'ndcg_by_num_targets': {'2-3': {'n': 295, 'hybrid': 0.02457277881092477, 'embedding_only': 0.011980240454392025, 'graph_only': 0.016514274906870442}, '4-6': {'n': 402, 'hybrid': 0.03739236930803283, 'embedding_only': 0.013226516671156903, 'graph_only': 0.01964573765013052}, '7-12': {'n': 467, 'hybrid': 0.048464079151248646, 'embedding_only': 0.01866505625236063, 'graph_only': 0.03204340470978897}, '13+': {'n': 336, 'hybrid': 0.08719549043658611, 'embedding_only': 0.034018062117772405, 'graph_only': 0.047472756485133064}}, 'ndcg_by_stage1_ceiling': {'none': {'n': 16, 'hybrid': 0.0}, '<=50%': {'n': 276, 'hybrid': 0.016519982285674136}, '>50%': {'n': 1208, 'hybrid': 0.057658606664347675}}, 'queries_with_no_target_in_stage1': 0.010666666666666666}
```

Figures: `figures/*.png`; case studies: `case_studies.md`.
