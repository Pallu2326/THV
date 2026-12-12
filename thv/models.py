"""Sentence encoder phi_enc (Eq. 7) and NLI entailment model p_NLI (Eq. 14).

The SBERT and cross-encoder classes are the configuration the paper describes.
HashingEncoder and LexicalNLI are lightweight stand-ins so the test-suite runs
without downloading models; they are NOT the paper's method.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class Encoder:
    name = "base"

    def __init__(self):
        self._cache: dict[str, np.ndarray] = {}

    def _encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised embeddings, shape (len(texts), d)."""
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if todo:
            for t, v in zip(todo, _normalize(np.asarray(self._encode(todo), dtype=np.float32))):
                self._cache[t] = v
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._cache[t] for t in texts])

    def sim(self, a: list[str], b: list[str]) -> np.ndarray:
        """Cosine similarity matrix, shape (len(a), len(b))."""
        return self.encode(a) @ self.encode(b).T


class SBERTEncoder(Encoder):
    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2"):
        super().__init__()
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()

    def _encode(self, texts):
        return self.model.encode(texts, batch_size=64, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False)


class HashingEncoder(Encoder):
    """Word + character-trigram hashing. Test stand-in only."""
    name = "hashing-test-encoder"

    def __init__(self, dim: int = 768):
        super().__init__()
        self.dim = dim

    def _encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            words = re.findall(r"[a-z0-9]+", t.lower())
            feats = words + [w[j:j + 3] for w in words for j in range(max(1, len(w) - 2))]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return out


class NLIModel:
    name = "base"

    def entail_prob(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        """P(premise entails hypothesis) for each aligned pair."""
        raise NotImplementedError


class CrossEncoderNLI(NLIModel):
    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
        self.name = model_name
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.entail_idx = next(i for i, l in id2label.items() if l.startswith("entail"))

    def entail_prob(self, premises, hypotheses):
        if not premises:
            return np.zeros(0)
        logits = np.asarray(self.model.predict(list(zip(premises, hypotheses)),
                                               batch_size=32, show_progress_bar=False))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[:, self.entail_idx]


class LexicalNLI(NLIModel):
    """Share of hypothesis content words found in the premise. Test stand-in only."""
    name = "lexical-test-nli"
    _stop = set("the a an of to and or in on for by with this that is are be shall will "
                "any all as at from its it their which".split())

    def entail_prob(self, premises, hypotheses):
        out = []
        for p, h in zip(premises, hypotheses):
            pw = set(re.findall(r"[a-z0-9]+", p.lower())) - self._stop
            hw = set(re.findall(r"[a-z0-9]+", h.lower())) - self._stop
            out.append(len(hw & pw) / len(hw) if hw else 1.0)
        return np.asarray(out)


def load_models(cfg, lightweight: bool = False) -> tuple[Encoder, NLIModel]:
    if lightweight:
        return HashingEncoder(), LexicalNLI()
    return SBERTEncoder(cfg.encoder_name), CrossEncoderNLI(cfg.nli_name)
