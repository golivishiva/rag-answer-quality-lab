"""Retrieval backends: TF-IDF (no downloads) or sentence-transformer embeddings."""
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Retriever:
    def __init__(self, chunks, backend: str = "tfidf"):
        self.chunks, self.backend = chunks, backend
        texts = [c["text"] for c in chunks]
        if backend == "tfidf":
            self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self.mat = self.vec.fit_transform(texts)
        elif backend == "embed":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise SystemExit("Install sentence-transformers to use --backends embed") from e
            self.model = SentenceTransformer(os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))
            self.mat = self.model.encode(texts, normalize_embeddings=True)
        else:
            raise ValueError(f"unknown backend: {backend}")

    def search(self, query: str, k: int):
        if self.backend == "tfidf":
            scores = (self.mat @ self.vec.transform([query]).T).toarray().ravel()
        else:
            scores = self.mat @ self.model.encode([query], normalize_embeddings=True)[0]
        idx = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in idx]
