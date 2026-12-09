"""Document encoders + vector index.

Encoders
  * ``sbert``  : sentence-transformers model (e.g. all-MiniLM-L6-v2, allenai-specter).
                 Requires `pip install sentence-transformers` and model download.
  * ``lsa``    : TF-IDF -> truncated SVD (latent semantic analysis).  Fully offline.
                 It *is* fitted on the snapshot's pool only, so no future text leaks.

Index
  * FAISS inner-product index over L2-normalised vectors (== cosine).
    ``flat`` = exact; ``hnsw`` = approximate, sub-linear query time.
"""
from __future__ import annotations

import numpy as np


class LSAEncoder:
    name = "lsa"

    def __init__(self, dim=128, max_features=100_000, seed=0):
        self.dim, self.max_features, self.seed = dim, max_features, seed

    def fit(self, texts):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", max_features=self.max_features,
                                   min_df=2, dtype=np.float32)
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(self.dim, X.shape[1] - 1), random_state=self.seed)
        self.svd.fit(X)
        return self

    def encode(self, texts, batch_size=None):
        Z = self.svd.transform(self.vec.transform(texts)).astype(np.float32)
        return _l2(Z)


class SBERTEncoder:
    name = "sbert"

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2", batch_size=64, device=None):
        self.model_name, self.batch_size, self.device = model, batch_size, device
        self._m = None

    def fit(self, texts):          # pretrained & frozen: nothing to fit
        return self

    def encode(self, texts, batch_size=None):
        if self._m is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover
                raise ImportError("pip install sentence-transformers to use the sbert encoder") from e
            self._m = SentenceTransformer(self.model_name, device=self.device)
        Z = self._m.encode(list(texts), batch_size=batch_size or self.batch_size, show_progress_bar=False,
                           convert_to_numpy=True, normalize_embeddings=True)
        return Z.astype(np.float32)


def make_encoder(cfg: dict):
    kind = cfg.get("encoder", "lsa")
    if kind == "lsa":
        return LSAEncoder(dim=cfg.get("dim", 128), seed=cfg.get("seed", 0))
    if kind == "sbert":
        return SBERTEncoder(model=cfg.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
                            batch_size=cfg.get("batch_size", 64))
    raise ValueError(kind)


def _l2(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.maximum(n, 1e-12)


class VectorIndex:
    def __init__(self, Z: np.ndarray, kind: str = "flat", hnsw_m: int = 32, ef_search: int = 128):
        import faiss
        self.Z = np.ascontiguousarray(Z, dtype=np.float32)
        d = self.Z.shape[1]
        self.kind, self.ef_search = kind, ef_search
        if kind == "flat":
            self.index = faiss.IndexFlatIP(d)
        elif kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(d, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = ef_search
        else:
            raise ValueError(kind)
        self.index.add(self.Z)

    def search(self, Q: np.ndarray, k: int):
        k = min(k, self.Z.shape[0])
        if self.kind == "hnsw":                     # efSearch must be >= k or recall collapses
            self.index.hnsw.efSearch = max(self.ef_search, k)
        D, I = self.index.search(np.ascontiguousarray(Q, dtype=np.float32), k)
        return D, I
