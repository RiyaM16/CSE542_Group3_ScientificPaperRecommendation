"""Serving layer used by the web UI and the CLI.  Builds ONE snapshot over the whole corpus
(everything known 'today') and answers ad-hoc queries: free text + optional seed papers."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from ..data.loaders import load_corpus
from ..features import FEATURES
from ..protocol import Query, Snapshot
from ..recommenders import baselines as B
from ..recommenders.hybrid import HybridRec

METHODS = ["hybrid_linear", "hybrid_lr", "hybrid_rrf", "embedding_only", "graph_only", "bm25", "tfidf", "citation_count"]


class RecService:
    def __init__(self, cfg: dict, weights_json: str | Path | None = None):
        self.cfg = cfg
        self.corpus = load_corpus(cfg["data"])
        self.snap = Snapshot(self.corpus, int(self.corpus.years.max()), cfg)
        self.lock = threading.Lock()
        self.weights, self.lr_weights = self._load_weights(weights_json)

    def _load_weights(self, path):
        p = Path(path) if path else Path(self.cfg["output_dir"]) / "summary.json"
        if p.exists():
            js = json.loads(p.read_text())
            conv = lambda d: {int(k): np.array([v[f] for f in FEATURES]) for k, v in d.items()}
            return conv(js["tuned_weights"]), conv(js["lr_weights"])
        w = np.zeros(len(FEATURES)); w[FEATURES.index("sem")] = 1; w[FEATURES.index("ppr")] = .5; w[FEATURES.index("pr")] = .3
        return {0: w}, {0: w}

    # ------------------------------------------------------------------
    def info(self):
        c = self.corpus
        return {"papers": len(c), "edges": c.n_edges, "years": [int(c.years.min()), int(c.years.max())],
                "methods": METHODS, "source": c.meta.get("source"), "encoder": self.snap.encoder.name}

    def paper(self, i: int) -> dict:
        c = self.corpus
        return {"id": int(i), "ext_id": c.ids[i], "title": c.titles[i], "abstract": c.abstracts[i],
                "year": int(c.years[i]), "cited_by": int(self.snap.indeg[i])}

    def search(self, text: str, n=8):
        if not text.strip():
            return []
        s = self.snap.tfidf.scores([text])[0]
        top = np.argsort(-s)[:n]
        return [self.paper(int(i)) for i in top if s[i] > 0]

    def sample_query(self, seed=None):
        rng = np.random.default_rng(seed)
        c = self.corpus
        cand = [i for i in range(len(c)) if len(c.refs[i]) >= 6 and c.years[i] >= c.years.max() - 2]
        i = int(rng.choice(cand))
        refs = rng.permutation(c.refs[i]).tolist()
        return {"title": c.titles[i], "abstract": c.abstracts[i], "seeds": [self.paper(j) for j in refs[:2]],
                "hidden_refs": [self.paper(j) for j in refs[2:]], "source_paper": self.paper(i)}

    def recommend(self, title: str, abstract: str, seed_ids: list[int], method: str = "hybrid_linear", n: int = 10,
                  explain: bool = True):
        if method not in METHODS:
            raise ValueError(f"unknown method {method}")
        seed_ids = [int(s) for s in seed_ids if 0 <= int(s) < self.snap.m][:10]
        k = len(seed_ids)
        q = Query(idx=-1, year=int(self.corpus.years.max()) + 1, text=f"{title}. {abstract}",
                  seeds_all=seed_ids, targets=[])
        with self.lock:
            s = self.snap
            expl = {}
            if method.startswith("hybrid"):
                mode = method.split("_")[1]
                wdict = self.weights if mode == "linear" else self.lr_weights
                kk = min(wdict, key=lambda t: abs(t - k))
                rec = HybridRec(s, self.cfg, mode, {k: wdict[kk]}, name=method)
                cs = rec.candidate_set([q], k)
                ranked = rec.recommend([q], k, n)[0]
                if explain:
                    pos = {int(c): j for j, c in enumerate(cs.cand[0]) if c >= 0}
                    for r in ranked:
                        if r >= 0:
                            expl[int(r)] = rec.explain(cs, 0, k, pos[int(r)])
            else:
                rec = {"embedding_only": B.EmbeddingRec, "graph_only": B.GraphOnlyRec, "bm25": B.BM25Rec,
                       "tfidf": B.TfidfRec, "citation_count": B.CitationCountRec}[method](s)
                ranked = rec.recommend([q], k, n)[0]
        out = []
        for r in ranked:
            if r < 0:
                continue
            d = self.paper(int(r))
            d["abstract"] = d["abstract"][:240] + ("…" if len(d["abstract"]) > 240 else "")
            if int(r) in expl:
                d["contributions"] = {f: round(v, 3) for f, v in expl[int(r)].items() if abs(v) > 1e-6}
            out.append(d)
        return {"method": method, "n_seeds": k, "results": out}
