# Results - ogbn-arxiv (auto-generated)

Papers: 169,343 · edges: 1,166,243 · val pool/queries: 90,941/50 · test pool/queries: 120,740/50 · avg hidden targets/query: 11.7

All numbers are on **temporally held-out test queries**; relevance labels (citation edges of the query paper) are not in the snapshot.

## Main results (k = 3 seed papers)

| method | ms_per_query | NDCG@10 | MAP@10 | Recall@10 | Recall@50 | Recall@100 | MRR | Coverage@10 | Novelty@10 |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.3017 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0041 | 18.1639 |
| citation_count | 0.2668 | 0.0958 | 0.0482 | 0.0565 | 0.1234 | 0.1674 | 0.2281 | 0.0001 | 7.9354 |
| pagerank | 0.2583 | 0.0289 | 0.0099 | 0.0265 | 0.0722 | 0.0775 | 0.0553 | 0.0001 | 9.3050 |
| bm25 | 13.9264 | 0.1815 | 0.0965 | 0.1326 | 0.2643 | 0.3477 | 0.3865 | 0.0041 | 17.7731 |
| tfidf | 9.9764 | 0.1739 | 0.0934 | 0.1067 | 0.2635 | 0.3775 | 0.4334 | 0.0041 | 17.7528 |
| embedding_only | 63.8215 | 0.2152 | 0.1172 | 0.1330 | 0.2710 | 0.3624 | 0.5235 | 0.0041 | 17.4301 |
| graph_only | 32.8420 | 0.2730 | 0.1608 | 0.1909 | 0.4204 | 0.5185 | 0.4966 | 0.0031 | 13.5113 |
| hybrid_rrf | 172.1982 | 0.3134 | 0.1816 | 0.2425 | 0.4904 | 0.5879 | 0.5174 | 0.0025 | 11.8551 |
| hybrid_lr | 170.7373 | 0.4114 | 0.2634 | 0.3097 | 0.5431 | 0.6255 | 0.6776 | 0.0029 | 12.5738 |
| hybrid_linear | 170.7526 | 0.3968 | 0.2523 | 0.2988 | 0.5106 | 0.6411 | 0.6758 | 0.0034 | 13.4683 |

## NDCG@10 by number of seed papers (k = 0 is pure cold start)

| method | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| bm25 | 0.1721 | 0.1745 | 0.1804 | 0.1815 |
| citation_count | 0.0931 | 0.0931 | 0.0933 | 0.0958 |
| embedding_only | 0.2139 | 0.2146 | 0.2147 | 0.2152 |
| graph_only | 0.0289 | 0.2092 | 0.2280 | 0.2730 |
| hybrid_linear | 0.3196 | 0.3508 | 0.3746 | 0.3968 |
| hybrid_lr | 0.3264 | 0.3601 | 0.3880 | 0.4114 |
| hybrid_rrf | 0.2102 | 0.2402 | 0.2872 | 0.3134 |
| pagerank | 0.0289 | 0.0289 | 0.0289 | 0.0289 |
| random | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| tfidf | 0.1671 | 0.1681 | 0.1712 | 0.1739 |

## Significance: hybrid vs best non-hybrid baseline (NDCG@10, k=3; paired bootstrap 95% CI)

| method | vs | mean_diff | ci_lo | ci_hi | p_boot | wilcoxon_p |
|---|---|---|---|---|---|---|
| hybrid_rrf | graph_only | 0.04036 | -0.00112 | 0.08465 | 0.05540 | 0.16708 |
| hybrid_lr | graph_only | 0.13841 | 0.09143 | 0.18842 | 0.00000 | 0.00001 |
| hybrid_linear | graph_only | 0.12374 | 0.06778 | 0.18283 | 0.00000 | 0.00012 |

## Feature-group ablations (k=3)

| variant | NDCG@10 | MAP@10 | Recall@10 |
|---|---|---|---|
| full hybrid (linear) | 0.3968 | 0.2523 | 0.2988 |
| - semantic | 0.3762 | 0.2381 | 0.2796 |
| - lexical | 0.4013 | 0.2613 | 0.2973 |
| - authority | 0.3508 | 0.2148 | 0.2483 |
| - proximity | 0.3603 | 0.2220 | 0.2591 |
| - recency | 0.3713 | 0.2328 | 0.2750 |
| - graph candidate expansion | 0.3937 | 0.2601 | 0.2648 |

## Stage-1 candidate pool size

| stage1_k | stage1_candidate_recall | NDCG@10 | Recall@10 | mean_candidates |
|---|---|---|---|---|
| 50 | 0.7581 | 0.4054 | 0.3027 | 1437.0200 |
| 100 | 0.7770 | 0.3978 | 0.2957 | 1473.1800 |
| 300 | 0.8233 | 0.4009 | 0.3008 | 1633.1000 |
| 1000 | 0.8834 | 0.3968 | 0.2988 | 2248.8000 |

## Cold-start slices (k=3)

| method | Recall@10_all | Recall@10_cold_targets | Recall@10_recent_targets | Recall@10_popular_targets |
|---|---|---|---|---|
| random | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| citation_count | 0.0583 | 0.0000 | 0.0000 | 0.0679 |
| pagerank | 0.0257 | 0.0000 | 0.0000 | 0.0299 |
| bm25 | 0.1063 | 0.2439 | 0.1503 | 0.0838 |
| tfidf | 0.0961 | 0.1951 | 0.1373 | 0.0798 |
| embedding_only | 0.1235 | 0.2073 | 0.1536 | 0.1098 |
| graph_only | 0.1767 | 0.1585 | 0.1046 | 0.1796 |
| hybrid_rrf | 0.2093 | 0.1463 | 0.1275 | 0.2196 |
| hybrid_lr | 0.2624 | 0.1220 | 0.1928 | 0.2854 |
| hybrid_linear | 0.2504 | 0.1098 | 0.1895 | 0.2735 |

(share of test targets that are 'cold': 14.1%)


## Efficiency

```
{'index': 'hnsw', 'n_docs': 120740, 'dim': 384, 'top_k': 1000, 'latency_ms_p50': 13.167949975468218, 'latency_ms_p95': 20.948865026002746}
{'load_data_s': 4.749728441238403, 'build_val_snapshot_s': 5118.589469909668, 'tuning_s': 114.85653638839722, 'build_test_snapshot_s': 8124.716164588928, 'hybrid_candidate_build_s': {0: 4.958745002746582, 1: 8.11432409286499, 2: 8.250820875167847, 3: 8.512237310409546}, 'evaluation_s': 55.89448308944702}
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
{'queries_zero_ndcg': {'embedding_only': 0.34, 'graph_only': 0.28, 'hybrid_linear': 0.12}, 'hybrid_beats_embedding_share': 0.78, 'embedding_beats_hybrid_share': 0.12, 'hybrid_beats_graph_share': 0.64, 'graph_beats_hybrid_share': 0.24, 'ndcg_by_num_targets': {'2-3': {'n': 6, 'hybrid': 0.12485478513256794, 'embedding_only': 0.0, 'graph_only': 0.15979784010098208}, '4-6': {'n': 15, 'hybrid': 0.3759659843937986, 'embedding_only': 0.20348011335113345, 'graph_only': 0.1897708557982153}, '7-12': {'n': 12, 'hybrid': 0.3759165514557316, 'embedding_only': 0.2660679332186657, 'graph_only': 0.19644288769441207}, '13+': {'n': 17, 'hybrid': 0.5258023171303494, 'embedding_only': 0.2656051001109775, 'graph_only': 0.44051387323274005}}, 'ndcg_by_stage1_ceiling': {'none': {'n': 1, 'hybrid': 0.0}, '<=50%': {'n': 4, 'hybrid': 0.09571914218558271}, '>50%': {'n': 45, 'hybrid': 0.4323417759254395}}, 'queries_with_no_target_in_stage1': 0.02}
```

Figures: `figures/*.png`; case studies: `case_studies.md`.
