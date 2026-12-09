import json
import io
import tarfile

import numpy as np

from paperrec.data.loaders import load_jsonl, load_ogbn_arxiv, save_jsonl
from paperrec.data.synthetic import generate_corpus


def test_synthetic_properties():
    c = generate_corpus(n_papers=1500, seed=3)
    assert np.all(np.diff(c.years) >= 0)
    src, dst = c.edge_arrays()
    assert (c.years[dst] < c.years[src]).all()          # only cites strictly earlier papers (no same-year)
    assert (src != dst).all()
    assert len(set(c.ids)) == len(c)


def test_synthetic_deterministic():
    a, b = generate_corpus(n_papers=500, seed=1), generate_corpus(n_papers=500, seed=1)
    assert a.titles == b.titles and a.refs == b.refs


def test_jsonl_roundtrip(tmp_path):
    c = generate_corpus(n_papers=300, seed=2)
    p = tmp_path / "c.jsonl.gz"
    save_jsonl(c, p)
    c2 = load_jsonl(p)
    assert len(c2) == len(c) and c2.n_edges == c.n_edges and np.array_equal(c2.years, c.years)


def test_jsonl_drops_dangling_refs_and_sorts(tmp_path):
    rows = [{"id": "b", "title": "B", "abstract": "x", "year": 2020, "references": ["a", "zzz"]},
            {"id": "a", "title": "A", "abstract": "y", "year": 2010, "references": []}]
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    c = load_jsonl(p)
    assert c.ids == ["a", "b"] and c.refs == [[], [0]]


def test_ogbn_arxiv_loader_on_fixture(tmp_path):
    import gzip
    raw = tmp_path / "arxiv"
    (raw / "raw").mkdir(parents=True); (raw / "mapping").mkdir()
    with gzip.open(raw / "raw/edge.csv.gz", "wt") as f:
        f.write("1,0\n2,0\n2,1\n")
    with gzip.open(raw / "raw/node_year.csv.gz", "wt") as f:
        f.write("2010\n2015\n2019\n")
    with gzip.open(raw / "mapping/nodeidx2paperid.csv.gz", "wt") as f:
        f.write("node idx,paper id\n0,100\n1,200\n2,300\n")
    tsv = tmp_path / "titleabs.tsv.gz"
    with gzip.open(tsv, "wt") as f:
        f.write("100\tOld paper\tabs a\n200\tMid paper\tabs b\n300\tNew paper\tabs c\n")
    c = load_ogbn_arxiv(tmp_path, tsv)
    assert c.titles == ["Old paper", "Mid paper", "New paper"]
    assert c.refs == [[], [0], [0, 1]] and c.years.tolist() == [2010, 2015, 2019]

    archive_path = tmp_path / "titleabs-download.tsv.gz"
    contents = b"100\tOld paper\tabs a\n200\tMid paper\tabs b\n300\tNew paper\tabs c\n"
    info = tarfile.TarInfo("titleabs.tsv")
    info.size = len(contents)
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.addfile(info, io.BytesIO(contents))
    archived = load_ogbn_arxiv(tmp_path, archive_path)
    assert archived.titles == c.titles and archived.refs == c.refs
