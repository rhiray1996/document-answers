"""Find the passages most likely to hold the answer."""

import math
import re
from collections import Counter, defaultdict

import numpy as np

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class KeywordSearch:
    """BM25: rare words that appear often in a short passage count most."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        counts = [Counter(words(t)) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts], float)
        self.size = len(texts)
        self.postings = defaultdict(list)
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        for i, c in enumerate(counts):
            for word, n in c.items():
                self.postings[word].append((i, n * (k1 + 1) / (n + norm[i])))
        self.idf = {w: math.log(1 + (self.size - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.postings.items()}

    def scores(self, queries: list[str]) -> np.ndarray:
        out = np.zeros((len(queries), self.size))
        for row, query in zip(out, queries):
            for word in words(query):
                for i, weight in self.postings.get(word, ()):
                    row[i] += self.idf[word] * weight
        return out


class MeaningSearch:
    """Embeddings: matches passages with a similar meaning, even with different words."""

    def __init__(self, texts: list[str]):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(EMBEDDER)
        self.vectors = self._encode(texts)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=256, show_progress_bar=False)

    def scores(self, queries: list[str]) -> np.ndarray:
        return self._encode(queries) @ self.vectors.T


def combine(*scores: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion: add up 1 / (k + rank), so different score scales do not matter."""
    total = np.zeros_like(scores[0], dtype=float)
    for s in scores:
        ranks = np.argsort(np.argsort(-s, axis=1, kind="stable"), axis=1, kind="stable")
        total += 1 / (k + 1 + ranks)
    return total


def top(scores: np.ndarray, n: int) -> np.ndarray:
    return np.argsort(-scores, axis=1, kind="stable")[:, :n]


def found_rate(scores: np.ndarray, wanted: list[int], n: int) -> float:
    """How often the right passage is in the first n results."""
    return float(np.mean([w in row for w, row in zip(wanted, top(scores, n))]))
