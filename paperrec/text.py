"""Lexical retrieval baselines: TF-IDF cosine and Okapi BM25 (sparse, vectorised)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


class TfidfIndex:
    def __init__(self, texts, max_features=200_000, min_df=2):
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", max_features=max_features,
                                   min_df=min_df, dtype=np.float32)
        self.X = self.vec.fit_transform(texts).tocsr()

    def transform(self, texts):
        return self.vec.transform(texts)

    def scores(self, qtexts) -> np.ndarray:
        Q = self.transform(qtexts)
        return (Q @ self.X.T).toarray()


class BM25Index:
    def __init__(self, texts, k1=1.2, b=0.75, min_df=1):
        self.cv = CountVectorizer(stop_words="english", min_df=min_df, dtype=np.float32)
        tf = self.cv.fit_transform(texts).tocsr()
        N = tf.shape[0]
        df = np.asarray((tf > 0).sum(0)).ravel()
        self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        avg = dl.mean()
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avg)
        w = tf.data * (k1 + 1) / denom
        self.W = sp.csr_matrix((w * self.idf[tf.col], (tf.row, tf.col)), shape=tf.shape, dtype=np.float32)

    def scores(self, qtexts) -> np.ndarray:
        Q = self.cv.transform(qtexts)
        Q.data[:] = 1.0                                  # binary query terms
        return (Q @ self.W.T).toarray()
