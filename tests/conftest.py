import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def cfg():
    from paperrec.config import load_config
    root = Path(__file__).resolve().parents[1]
    c = load_config(root / "configs/smoke.yaml")
    c["data"]["synthetic"]["n_papers"] = 2500
    c["output_dir"] = str(root / "results" / "test_tmp")
    return c


@pytest.fixture(scope="session")
def corpus(cfg):
    from paperrec.data.loaders import load_corpus
    return load_corpus(cfg["data"])


@pytest.fixture(scope="session")
def snap(corpus, cfg):
    from paperrec.protocol import Snapshot
    return Snapshot(corpus, cfg["protocol"]["val_cutoff"], cfg)


@pytest.fixture(scope="session")
def queries(corpus, snap, cfg):
    from paperrec.protocol import build_queries
    return build_queries(corpus, snap, cfg["protocol"]["val_cutoff"], cfg["protocol"]["test_end"], cfg)
