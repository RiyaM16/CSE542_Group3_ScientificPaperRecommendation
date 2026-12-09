"""Synthetic scientific-literature generator (offline fallback).

WHY THIS EXISTS
    The build environment for this project had no access to arXiv / Semantic
    Scholar / HuggingFace, so the whole pipeline is verified on a generated
    corpus.  The generator reproduces the *structural* phenomena the project
    cares about so that every code path (temporal split, cold start, hybrid
    reranking, ...) is exercised:

      * time-ordered publication, growing volume per year
      * topics grouped into fields; topical homophily in citations
      * preferential attachment (rich-get-richer) + recency decay
      * vocabulary mismatch: each concept has several synonyms, every paper
        favours its own "dialect"  (hurts lexical matching, helps embeddings)
      * "method" papers on a separate vocabulary that application papers cite
        across topics (methodological lineage: semantically distant but
        citation-relevant)

    IMPORTANT: because the generator *encodes* these assumptions, results on
    synthetic data validate the code and the protocol, NOT the scientific
    claim.  Scientific conclusions require the real-data loaders.
"""
from __future__ import annotations

import numpy as np

from .schema import Corpus

_SYL = ["ra", "ko", "mi", "ta", "ve", "lu", "sa", "ne", "po", "di", "gu", "fa", "bi", "zo", "he", "wu"]


def _word(rng, n_syl=None):
    n_syl = n_syl or rng.integers(2, 4)
    return "".join(rng.choice(_SYL, size=n_syl))


def _vocab(rng, n, used):
    out = []
    while len(out) < n:
        w = _word(rng, rng.integers(2, 4)) + _word(rng, 1)
        if w not in used:
            used.add(w)
            out.append(w)
    return out


def generate_corpus(
    n_papers: int = 20000,
    year_start: int = 2005,
    year_end: int = 2024,
    n_fields: int = 6,
    topics_per_field: int = 5,
    n_method_topics: int = 8,
    concepts_per_topic: int = 12,
    synonyms_per_concept: int = 4,
    mean_refs: float = 12.0,
    method_fraction: float = 0.08,
    p_same_topic: float = 0.55,
    p_same_field: float = 0.12,
    p_method: float = 0.20,
    growth: float = 0.12,
    seed: int = 0,
) -> Corpus:
    rng = np.random.default_rng(seed)
    used: set = set()
    n_topics = n_fields * topics_per_field
    field_of_topic = np.repeat(np.arange(n_fields), topics_per_field)

    # ---- vocabulary --------------------------------------------------------
    topic_vocab = [[_vocab(rng, synonyms_per_concept, used) for _ in range(concepts_per_topic)]
                   for _ in range(n_topics)]
    method_vocab = [[_vocab(rng, synonyms_per_concept, used) for _ in range(concepts_per_topic)]
                    for _ in range(n_method_topics)]
    field_words = [_vocab(rng, 25, used) for _ in range(n_fields)]
    general = _vocab(rng, 250, used)
    gen_p = 1.0 / np.arange(1, len(general) + 1)
    gen_p /= gen_p.sum()
    # each application topic prefers 2 method topics
    topic_methods = np.stack([rng.choice(n_method_topics, 2, replace=False) for _ in range(n_topics)])

    # ---- papers per year (exponential growth) -------------------------------
    years_axis = np.arange(year_start, year_end + 1)
    w = np.exp(growth * (years_axis - year_start))
    per_year = np.maximum(1, np.round(n_papers * w / w.sum()).astype(int))
    per_year[-1] += n_papers - per_year.sum()
    years = np.repeat(years_axis, per_year).astype(np.int32)
    n = len(years)

    is_method = rng.random(n) < method_fraction
    method_topic = rng.integers(0, n_method_topics, n)        # used when is_method
    topic_pop = rng.dirichlet(np.ones(n_topics) * 2.0)        # skewed topic popularity
    primary = rng.choice(n_topics, size=n, p=topic_pop)       # application topic

    def _tokens(i, n_tok, title=False):
        toks = []
        dialect = rng.integers(0, synonyms_per_concept)       # paper's preferred synonym index
        if is_method[i]:
            vocab_pool = [(method_vocab[method_topic[i]], 1.0)]
        else:
            vocab_pool = [(topic_vocab[primary[i]], 0.8)]
            if rng.random() < 0.35:                            # secondary topic in same field
                f = field_of_topic[primary[i]]
                cands = np.where(field_of_topic == f)[0]
                vocab_pool.append((topic_vocab[rng.choice(cands)], 0.2))
        for _ in range(n_tok):
            r = rng.random()
            if r < (0.75 if title else 0.45):
                vp = vocab_pool[rng.integers(0, len(vocab_pool))][0] if len(vocab_pool) > 1 else vocab_pool[0][0]
                c = vp[rng.integers(0, concepts_per_topic)]
                toks.append(c[dialect] if rng.random() < 0.6 else c[rng.integers(0, synonyms_per_concept)])
            elif r < (0.8 if title else 0.55) and not is_method[i] and rng.random() < 0.5:
                m = topic_methods[primary[i]][rng.integers(0, 2)]
                c = method_vocab[m][rng.integers(0, concepts_per_topic)]
                toks.append(c[rng.integers(0, synonyms_per_concept)])
            elif r < (0.9 if title else 0.65):
                f = field_of_topic[primary[i]] if not is_method[i] else rng.integers(0, n_fields)
                toks.append(field_words[f][rng.integers(0, 25)])
            else:
                toks.append(general[rng.choice(len(general), p=gen_p)])
        return toks

    titles, abstracts = [], []
    for i in range(n):
        titles.append(" ".join(_tokens(i, rng.integers(6, 11), title=True)))
        abstracts.append(" ".join(_tokens(i, rng.integers(60, 110))))

    # ---- citations, generated in publication order --------------------------
    indeg = np.zeros(n)
    refs = [[] for _ in range(n)]
    year_start_idx = {y: int(np.searchsorted(years, y, side="left")) for y in years_axis}
    topic_members = {t: [] for t in range(n_topics)}      # application papers by topic
    field_members = {f: [] for f in range(n_fields)}
    method_members = {m: [] for m in range(n_method_topics)}
    all_members: list = []

    def _pick(pool, i, k):
        if len(pool) == 0 or k <= 0:
            return []
        arr = np.asarray(pool)
        age = years[i] - years[arr]
        wgt = (indeg[arr] + 1.0) * np.exp(-age / 6.0)
        wgt = wgt / wgt.sum()
        k = min(k, len(arr))
        return list(rng.choice(arr, size=k, replace=False, p=wgt))

    for i in range(n):
        # papers published in the same year cannot cite each other (registration is delayed below)
        k_total = int(np.clip(rng.lognormal(np.log(mean_refs) - 0.2, 0.6), 2, 60))
        chosen = set()
        n_m = rng.binomial(k_total, p_method) if not is_method[i] else rng.binomial(k_total, 0.1)
        n_t = rng.binomial(k_total - n_m, p_same_topic / (1 - p_method))
        n_f = rng.binomial(k_total - n_m - n_t, p_same_field / max(1e-9, (1 - p_method - p_same_topic)))
        n_r = k_total - n_m - n_t - n_f
        if is_method[i]:
            own = method_members[method_topic[i]]
            chosen.update(_pick(own, i, n_t))
            chosen.update(_pick(all_members, i, n_f + n_r))
            chosen.update(_pick(method_members[method_topic[i]], i, n_m))
        else:
            chosen.update(_pick(topic_members[primary[i]], i, n_t))
            f = field_of_topic[primary[i]]
            chosen.update(_pick(field_members[f], i, n_f))
            pm = []
            for m in topic_methods[primary[i]]:
                pm += method_members[m]
            chosen.update(_pick(pm, i, n_m))
            chosen.update(_pick(all_members, i, n_r))
        chosen.discard(i)
        refs[i] = sorted(int(c) for c in chosen)
        for c in refs[i]:
            indeg[c] += 1
        # register i as citable only from the next year on (no same-year citation)
        # register a whole year as citable only once that year is fully generated
        if i + 1 == n or years[i + 1] > years[i]:
            y0 = year_start_idx[int(years[i])]
            for j in range(y0, i + 1):
                all_members.append(j)
                if is_method[j]:
                    method_members[method_topic[j]].append(j)
                else:
                    topic_members[primary[j]].append(j)
                    field_members[field_of_topic[primary[j]]].append(j)

    ids = [f"SYN{i:07d}" for i in range(n)]
    topic = np.where(is_method, -1 - method_topic, primary).astype(np.int32)
    return Corpus(ids=ids, titles=titles, abstracts=abstracts, years=years, refs=refs, topic=topic,
                  meta={"source": "synthetic", "seed": seed})
