"""Core data container shared by every loader and every pipeline stage."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Corpus:
    """A bibliographic corpus.

    `refs[i]` is the list of *row indices* (into this corpus) that paper i cites.
    Only references that resolve to another paper inside the corpus are kept.
    `topic` is optional ground-truth metadata (synthetic data only) used for
    embedding-quality diagnostics; it is never used by any recommender.
    """

    ids: List[str]
    titles: List[str]
    abstracts: List[str]
    years: np.ndarray                      # int32, shape (n,)
    refs: List[List[int]]
    topic: Optional[np.ndarray] = None     # int32, shape (n,), diagnostics only
    meta: Dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.ids)
        assert len(self.titles) == n and len(self.abstracts) == n
        assert len(self.years) == n and len(self.refs) == n
        self.years = np.asarray(self.years, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.ids)

    def text(self, i: int) -> str:
        return f"{self.titles[i]}. {self.abstracts[i]}"

    def texts(self, idx=None) -> List[str]:
        idx = range(len(self)) if idx is None else idx
        return [self.text(int(i)) for i in idx]

    @property
    def n_edges(self) -> int:
        return int(sum(len(r) for r in self.refs))

    def edge_arrays(self):
        """Return (src, dst) int arrays; src cites dst."""
        src = np.fromiter((i for i, r in enumerate(self.refs) for _ in r), dtype=np.int64)
        dst = np.fromiter((j for r in self.refs for j in r), dtype=np.int64)
        return src, dst
