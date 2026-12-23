"""Intent matching on the CPU: a small embedding model and a linear classifier trained at compile time."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .graph import OFF_MAP

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(1)
def _model():
    from fastembed import TextEmbedding
    return TextEmbedding(MODEL, threads=2)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s':]", " ", text.lower())).strip()


def embed(texts: list[str]) -> np.ndarray:
    v = np.array(list(_model().embed([clean(t) for t in texts])), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Matcher:
    def __init__(self, labels, coef, bias, vectors, owner, min_prob, min_sim):
        self.labels, self.coef, self.bias = list(labels), coef, bias
        self.vectors, self.owner = vectors, owner
        self.min_prob, self.min_sim = float(min_prob), float(min_sim)

    @classmethod
    def train(cls, examples: dict[str, list[str]], held: dict[str, list[str]]) -> "Matcher":
        from sklearn.linear_model import LogisticRegression
        labels = sorted(examples)
        texts = [(t, i) for i, l in enumerate(labels) for t in examples[l]]
        X, y = embed([t for t, _ in texts]), np.array([i for _, i in texts])
        m = LogisticRegression(alpha=1 / 20, max_iter=3000, class_weight="balanced").fit(X, y)
        self = cls(labels, m.coef_.astype(np.float32), m.intercept_.astype(np.float32), X, y, 0, 0)
        self._calibrate(held)
        return self

    def _calibrate(self, held: dict[str, list[str]]) -> None:
        """Pick the thresholds on phrasings kept out of training. A wrong match costs three times a miss."""
        rows = [(l, *self.raw(t)) for l, ts in held.items() for t in ts]
        best = None
        for p in np.arange(0.2, 0.75, 0.05):
            for s in np.arange(0.3, 0.75, 0.05):
                cost = 0
                for label, got, prob, sim in rows:
                    got = got if prob >= p and sim >= s else OFF_MAP
                    cost += 0 if got == label else 1 if got == OFF_MAP else 3
                if best is None or cost < best[0]:
                    best = (cost, p, s)
        _, self.min_prob, self.min_sim = best

    def raw(self, text: str) -> tuple[str, float, float]:
        v = embed([text])[0]
        z = self.coef @ v + self.bias
        p = np.exp(z - z.max())
        p /= p.sum()
        i = int(p.argmax())
        return self.labels[i], float(p[i]), float((self.vectors[self.owner == i] @ v).max())

    def match(self, text: str) -> tuple[str, float]:
        """The intent and how sure we are. Off the map when not sure enough."""
        if not clean(text):
            return OFF_MAP, 0.0
        label, p, sim = self.raw(text)
        return (label, p) if p >= self.min_prob and sim >= self.min_sim else (OFF_MAP, p)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, labels=np.array(self.labels), coef=self.coef, bias=self.bias, vectors=self.vectors,
                            owner=self.owner, min_prob=self.min_prob, min_sim=self.min_sim)

    @classmethod
    def load(cls, path: Path) -> "Matcher":
        d = np.load(path, allow_pickle=False)
        embed(["warm up"])  # load the model now, not on the first turn
        return cls(d["labels"].tolist(), *(d[k] for k in ("coef", "bias", "vectors", "owner", "min_prob", "min_sim")))
