"""Real-data loaders.

Supported inputs
----------------
1. Generic JSONL (recommended; works with Semantic Scholar / unarXive / S2ORC
   exports after a trivial conversion).  One JSON object per line:
       {"id": "...", "title": "...", "abstract": "...", "year": 2019,
        "references": ["id1", "id2", ...]}
   References pointing outside the file are dropped.

2. ogbn-arxiv raw files (OGB, 169k CS arXiv papers, 1.17M citation edges,
   years 2007-2020).  Needs the OGB zip *and* the MAG title/abstract dump.
   See README section "Real data".

Everything here is pure numpy/pandas; no torch / ogb package is required.
"""
from __future__ import annotations

import gzip
import json
import tarfile
from pathlib import Path
from typing import Optional

import numpy as np

from .schema import Corpus


def load_jsonl(path: str | Path, max_papers: Optional[int] = None, min_year: Optional[int] = None) -> Corpus:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("year") is None or not (r.get("title") or "").strip():
                continue
            if min_year and int(r["year"]) < min_year:
                continue
            rows.append(r)
            if max_papers and len(rows) >= max_papers:
                break
    # sort by year so row order is chronological (stable)
    rows.sort(key=lambda r: int(r["year"]))
    id2row = {str(r["id"]): i for i, r in enumerate(rows)}
    refs = []
    for r in rows:
        rr = {id2row[str(x)] for x in (r.get("references") or []) if str(x) in id2row}
        rr.discard(id2row[str(r["id"])])
        refs.append(sorted(rr))
    return Corpus(
        ids=[str(r["id"]) for r in rows],
        titles=[r["title"].strip() for r in rows],
        abstracts=[(r.get("abstract") or "").strip() for r in rows],
        years=np.array([int(r["year"]) for r in rows], dtype=np.int32),
        refs=refs,
        meta={"source": str(path)},
    )


def save_jsonl(corpus: Corpus, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as fh:
        for i in range(len(corpus)):
            fh.write(json.dumps({
                "id": corpus.ids[i], "title": corpus.titles[i], "abstract": corpus.abstracts[i],
                "year": int(corpus.years[i]),
                "references": [corpus.ids[j] for j in corpus.refs[i]],
            }) + "\n")


def load_ogbn_arxiv(raw_dir: str | Path, titleabs_tsv: str | Path, max_papers: Optional[int] = None) -> Corpus:
    """Load ogbn-arxiv from the *unpacked* OGB download plus the MAG titleabs dump.

    raw_dir must contain (after unzipping ``arxiv.zip``):
        arxiv/raw/edge.csv.gz                  # "src,dst" = node src cites node dst
        arxiv/raw/node_year.csv.gz             # one year per node
        arxiv/mapping/nodeidx2paperid.csv.gz   # node idx -> MAG paper id
    titleabs_tsv: tab separated, no header, columns = MAG paper id, title, abstract
        (the file distributed through the OGB ogbn-arxiv page, ``titleabs.tsv``).
    """
    import pandas as pd

    raw_dir = Path(raw_dir)
    def _find(rel):
        for cand in (raw_dir / rel, raw_dir / "arxiv" / rel):
            if cand.exists():
                return cand
        raise FileNotFoundError(f"{rel} not found under {raw_dir}")

    edges = pd.read_csv(_find("raw/edge.csv.gz"), header=None, names=["src", "dst"])
    years = pd.read_csv(_find("raw/node_year.csv.gz"), header=None)[0].to_numpy()
    mapping = pd.read_csv(_find("mapping/nodeidx2paperid.csv.gz"))
    mag_col = [c for c in mapping.columns if "paper" in c.lower()][0]
    mag = mapping[mag_col].to_numpy()
    titleabs_path = Path(titleabs_tsv)
    if tarfile.is_tarfile(titleabs_path):
        with tarfile.open(titleabs_path, "r:*") as archive:
            member = next((m for m in archive.getmembers()
                           if m.isfile() and Path(m.name).name == "titleabs.tsv"), None)
            if member is None:
                raise ValueError(f"no titleabs.tsv member found in {titleabs_path}")
            titleabs_file = archive.extractfile(member)
            if titleabs_file is None:
                raise ValueError(f"could not read titleabs.tsv from {titleabs_path}")
            ta = pd.read_csv(titleabs_file, sep="\t", header=None, names=["mag", "title", "abstract"],
                             dtype={"mag": np.int64}, quoting=3, on_bad_lines="skip")
    else:
        ta = pd.read_csv(titleabs_path, sep="\t", header=None, names=["mag", "title", "abstract"],
                         dtype={"mag": np.int64}, quoting=3, on_bad_lines="skip")
    ta = ta.drop_duplicates("mag").set_index("mag")
    n = len(years)
    have = np.isin(mag, ta.index.to_numpy())
    keep = np.where(have)[0]
    if max_papers:
        keep = keep[np.argsort(years[keep], kind="stable")][:max_papers]
    keep = keep[np.argsort(years[keep], kind="stable")]
    old2new = -np.ones(n, dtype=np.int64)
    old2new[keep] = np.arange(len(keep))
    s, d = old2new[edges.src.to_numpy()], old2new[edges.dst.to_numpy()]
    ok = (s >= 0) & (d >= 0) & (s != d)
    s, d = s[ok], d[ok]
    refs = [[] for _ in range(len(keep))]
    for a, b in zip(s.tolist(), d.tolist()):
        refs[a].append(b)
    refs = [sorted(set(r)) for r in refs]
    rows = ta.loc[mag[keep]]
    return Corpus(
        ids=[f"mag{m}" for m in mag[keep]],
        titles=rows["title"].fillna("").tolist(),
        abstracts=rows["abstract"].fillna("").tolist(),
        years=years[keep].astype(np.int32),
        refs=refs,
        meta={"source": "ogbn-arxiv"},
    )


def load_corpus(cfg_data: dict) -> Corpus:
    """Dispatch on cfg['data']['source']: synthetic | jsonl | ogbn_arxiv."""
    src = cfg_data["source"]
    if src == "synthetic":
        from .synthetic import generate_corpus
        return generate_corpus(**cfg_data.get("synthetic", {}))
    if src == "jsonl":
        return load_jsonl(cfg_data["path"], cfg_data.get("max_papers"), cfg_data.get("min_year"))
    if src == "ogbn_arxiv":
        return load_ogbn_arxiv(cfg_data["raw_dir"], cfg_data["titleabs_tsv"], cfg_data.get("max_papers"))
    raise ValueError(f"unknown data source {src}")
