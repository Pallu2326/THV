"""Persistent disk cache for sentence embeddings and NLI probabilities.

Encoding long contracts and running the NLI cross-encoder are the slow parts of
`thv bench` and `thv reverify`. Wrapping the models with these classes stores every
result in one SQLite file keyed by (model name, text), so a second run with the
same models is fast. Results are identical with and without the cache.
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np

from .models import Encoder, NLIModel


def _key(model: str, *texts: str) -> str:
    h = hashlib.sha1(model.encode())
    for t in texts:
        h.update(b"\x00" + t.encode("utf-8", "surrogatepass"))
    return h.hexdigest()


class _Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
        self.db.execute("CREATE TABLE IF NOT EXISTS nli (k TEXT PRIMARY KEY, v REAL)")
        self.db.commit()

    def get_many(self, table: str, keys: list[str]) -> dict:
        out = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = f"SELECT k, v FROM {table} WHERE k IN ({','.join('?' * len(chunk))})"
            out.update(dict(self.db.execute(q, chunk).fetchall()))
        return out

    def put_many(self, table: str, items: list[tuple]):
        self.db.executemany(f"INSERT OR REPLACE INTO {table} VALUES (?, ?)", items)
        self.db.commit()


class CachedEncoder(Encoder):
    def __init__(self, base: Encoder, path: str | Path):
        super().__init__()
        self.base, self.store = base, _Store(path)
        self.name, self.dim = base.name, base.dim

    def _encode(self, texts):
        keys = [_key(self.name, t) for t in texts]
        have = self.store.get_many("emb", keys)
        todo = [t for t, k in zip(texts, keys) if k not in have]
        if todo:
            new = self.base.encode(todo)
            self.store.put_many("emb", [(_key(self.name, t), v.astype(np.float32).tobytes())
                                        for t, v in zip(todo, new)])
            have.update({_key(self.name, t): v.astype(np.float32).tobytes() for t, v in zip(todo, new)})
        return np.stack([np.frombuffer(have[k], dtype=np.float32) for k in keys])


class CachedNLI(NLIModel):
    def __init__(self, base: NLIModel, path: str | Path):
        self.base, self.store = base, _Store(path)
        self.name = base.name

    def entail_prob(self, premises, hypotheses):
        keys = [_key(self.name, p, h) for p, h in zip(premises, hypotheses)]
        have = self.store.get_many("nli", keys)
        idx = [i for i, k in enumerate(keys) if k not in have]
        if idx:
            new = self.base.entail_prob([premises[i] for i in idx], [hypotheses[i] for i in idx])
            items = [(keys[i], float(v)) for i, v in zip(idx, new)]
            self.store.put_many("nli", items)
            have.update(dict(items))
        return np.asarray([have[k] for k in keys], dtype=float)


def cached_models(encoder: Encoder, nli: NLIModel | None, path: str | Path):
    return CachedEncoder(encoder, path), (CachedNLI(nli, path) if nli is not None else None)
