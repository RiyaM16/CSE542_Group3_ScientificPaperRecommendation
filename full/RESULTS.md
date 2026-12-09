# Results - ogbn-arxiv (auto-generated)

Papers: 169,343 · edges: 1,166,243 · val pool/queries: 90,941/500 · test pool/queries: 120,740/500 · avg hidden targets/query: 11.2

All numbers are on **temporally held-out test queries**; relevance labels (citation edges of the query paper) are not in the snapshot.

## Main results (k = 3 seed papers)

| method | ms_per_query | NDCG@10 | MAP@10 | Recall@10 | Recall@50 | Recall@100 | MRR | Coverage@10 | Novelty@10 |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.2301 | 0.0001 | 0.0000 | 0.0001 | 0.0008 | 0.0009 | 0.0005 | 0.0406 | 18.1509 |
| citation_count | 0.0429 | 0.1018 | 0.0515 | 0.0573 | 0.1115 | 0.1498 | 0.2624 | 0.0001 | 7.9273 |
| pagerank | 0.0391 | 0.0294 | 0.0080 | 0.0277 | 0.0694 | 0.0747 | 0.0594 | 0.0001 | 9.3050 |
| bm25 | 6.5298 | 0.1791 | 0.0981 | 0.1325 | 0.2493 | 0.3071 | 0.3969 | 0.0374 | 17.7636 |
| tfidf | 6.5909 | 0.1740 | 0.0948 | 0.1296 | 0.2729 | 0.3425 | 0.3832 | 0.0374 | 17.8717 |
| embedding_only | 3.9036 | 0.1853 | 0.0999 | 0.1426 | 0.2917 | 0.3705 | 0.3955 | 0.0377 | 17.5991 |
| graph_only | 29.6609 | 0.2902 | 0.1761 | 0.2227 | 0.4658 | 0.5666 | 0.5195 | 0.0252 | 13.7117 |
| hybrid_rrf | 49.8374 | 0.3089 | 0.1858 | 0.2432 | 0.5222 | 0.6401 | 0.5318 | 0.0186 | 12.0316 |
| hybrid_lr | 48.8935 | 0.3991 | 0.2602 | 0.3152 | 0.5856 | 0.6955 | 0.6304 | 0.0233 | 13.3910 |
| hybrid_linear | 48.8918 | 0.4015 | 0.2621 | 0.3162 | 0.5848 | 0.6817 | 0.6452 | 0.0224 | 13.2187 |

## NDCG@10 by number of seed papers (k = 0 is pure cold start)

| method | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| bm25 | 0.1713 | 0.1737 | 0.1768 | 0.1791 |
| citation_count | 0.0991 | 0.1004 | 0.1014 | 0.1018 |
| embedding_only | 0.1771 | 0.1800 | 0.1827 | 0.1853 |
| graph_only | 0.0288 | 0.2383 | 0.2635 | 0.2902 |
| hybrid_linear | 0.2994 | 0.3393 | 0.3631 | 0.4015 |
| hybrid_lr | 0.3007 | 0.3401 | 0.3668 | 0.3991 |
| hybrid_rrf | 0.1998 | 0.2532 | 0.2861 | 0.3089 |
| pagerank | 0.0288 | 0.0292 | 0.0294 | 0.0294 |
| random | 0.0000 | 0.0005 | 0.0000 | 0.0001 |
| tfidf | 0.1669 | 0.1690 | 0.1713 | 0.1740 |

## Significance: hybrid vs best non-hybrid baseline (NDCG@10, k=3; paired bootstrap 95% CI)

| method | vs | mean_diff | ci_lo | ci_hi | p_boot | wilcoxon_p |
|---|---|---|---|---|---|---|
| hybrid_rrf | graph_only | 0.01864 | 0.00240 | 0.03454 | 0.02420 | 0.01193 |
| hybrid_lr | graph_only | 0.10885 | 0.08978 | 0.12720 | 0.00000 | 0.00000 |
| hybrid_linear | graph_only | 0.11123 | 0.09391 | 0.12865 | 0.00000 | 0.00000 |

## Feature-group ablations (k=3)

| variant | NDCG@10 | MAP@10 | Recall@10 |
|---|---|---|---|
| full hybrid (linear) | 0.4015 | 0.2621 | 0.3162 |
| - semantic | 0.3965 | 0.2598 | 0.3124 |
| - lexical | 0.3848 | 0.2512 | 0.3037 |
| - authority | 0.3739 | 0.2395 | 0.3008 |
| - proximity | 0.3179 | 0.1923 | 0.2409 |
| - recency | 0.3904 | 0.2524 | 0.3097 |
| - graph candidate expansion | 0.3878 | 0.2537 | 0.3015 |

## Stage-1 candidate pool size

| stage1_k | stage1_candidate_recall | NDCG@10 | Recall@10 | mean_candidates |
|---|---|---|---|---|
| 50 | 0.7575 | 0.3895 | 0.3043 | 1208.4760 |
| 100 | 0.7761 | 0.3941 | 0.3083 | 1244.8260 |
| 300 | 0.8127 | 0.3982 | 0.3143 | 1404.7320 |
| 1000 | 0.8658 | 0.4015 | 0.3162 | 2019.3320 |

## Cold-start slices (k=3)

| method | Recall@10_all | Recall@10_cold_targets | Recall@10_recent_targets | Recall@10_popular_targets |
|---|---|---|---|---|
| random | 0.0002 | 0.0000 | 0.0003 | 0.0002 |
| citation_count | 0.0648 | 0.0000 | 0.0000 | 0.0756 |
| pagerank | 0.0301 | 0.0000 | 0.0000 | 0.0352 |
| bm25 | 0.1046 | 0.2170 | 0.1494 | 0.0857 |
| tfidf | 0.1049 | 0.2269 | 0.1529 | 0.0844 |
| embedding_only | 0.1135 | 0.2269 | 0.1591 | 0.0945 |
| graph_only | 0.1887 | 0.1060 | 0.1251 | 0.2026 |
| hybrid_rrf | 0.2063 | 0.0960 | 0.1171 | 0.2248 |
| hybrid_lr | 0.2622 | 0.1409 | 0.2300 | 0.2826 |
| hybrid_linear | 0.2592 | 0.1509 | 0.2328 | 0.2774 |

(share of test targets that are 'cold': 14.4%)


## Efficiency

```
{'index': 'hnsw', 'n_docs': 120740, 'dim': 384, 'top_k': 1000, 'latency_ms_p50': 3.4804789997906482, 'latency_ms_p95': 4.778350999663415}
{'load_data_s': 6.296771287918091, 'build_val_snapshot_s': 372.36345291137695, 'tuning_s': 1118.7386162281036, 'build_test_snapshot_s': 488.3353078365326, 'hybrid_candidate_build_s': {0: 18.078935146331787, 1: 21.61986517906189, 2: 22.559711694717407, 3: 24.219775438308716}, 'evaluation_s': 183.7733497619629}
```

## Leakage audit

```
{'val': {'pool_years_le_cutoff': True, 'queries_after_cutoff': True, 'queries_not_in_pool': True, 'graph_shape_is_pool': True, 'graph_edge_count_matches_pool_edges': True, 'graph_no_edge_from_future': True, 'graph_no_edge_to_future': True, 'no_query_edges_in_graph': True, 'seeds_targets_disjoint_and_in_pool': True, 'text_models_fit_on_pool_only': True}, 'test': {'pool_years_le_cutoff': True, 'queries_after_cutoff': True, 'queries_not_in_pool': True, 'graph_shape_is_pool': True, 'graph_edge_count_matches_pool_edges': True, 'graph_no_edge_from_future': True, 'graph_no_edge_to_future': True, 'no_query_edges_in_graph': True, 'seeds_targets_disjoint_and_in_pool': True, 'text_models_fit_on_pool_only': True}}
```

## Embedding / graph diagnostics

```
{'probe_papers': 200, 'k': 10, 'neighbour_citation_agreement': 0.413, 'random_citation_agreement': 0.015}
{'n_nodes': 120740, 'n_edges': 622466, 'in_degree': {'p50': 1.0, 'p90': 9.0, 'p99': 62.0, 'max': 6245.0, 'mean': 5.155425071716309}, 'out_degree': {'p50': 3.0, 'p90': 13.0, 'p99': 31.0, 'max': 432.0, 'mean': 5.155425071716309}, 'frac_uncited': 0.38258240848103364, 'frac_no_refs': 0.13912539340732152, 'avg_local_clustering': 0.23219873422725018, 'sampled_nodes': 3000, 'top_pagerank_nodes': [12760, 20761, 29914, 24589, 33350]}
```

## Error analysis

```
{'queries_zero_ndcg': {'embedding_only': 0.346, 'graph_only': 0.238, 'hybrid_linear': 0.11}, 'hybrid_beats_embedding_share': 0.774, 'embedding_beats_hybrid_share': 0.146, 'hybrid_beats_graph_share': 0.652, 'graph_beats_hybrid_share': 0.234, 'ndcg_by_num_targets': {'2-3': {'n': 88, 'hybrid': 0.31778196565165606, 'embedding_only': 0.1448394440651036, 'graph_only': 0.2079697887247873}, '4-6': {'n': 111, 'hybrid': 0.35707729855906833, 'embedding_only': 0.18224537765667378, 'graph_only': 0.23719783704752534}, '7-12': {'n': 137, 'hybrid': 0.3651640712494557, 'embedding_only': 0.15607649227811213, 'graph_only': 0.24597239246525868}, '13+': {'n': 164, 'hybrid': 0.5067553054496617, 'embedding_only': 0.23339065828979327, 'graph_only': 0.40726571531056316}}, 'ndcg_by_stage1_ceiling': {'<=50%': {'n': 16, 'hybrid': 0.09048855037848896}, '>50%': {'n': 484, 'hybrid': 0.41175190943443485}}, 'queries_with_no_target_in_stage1': 0.0}
```

Figures: `figures/*.png`; case studies: `case_studies.md`.
