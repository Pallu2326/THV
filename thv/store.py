"""SQLite audit store (Section 4.4, "Reproducibility"). Every draft and review is
logged with its inputs, outputs and a SHA-256 hash of the canonical bundle."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  case_id TEXT PRIMARY KEY, contract_type TEXT NOT NULL, jurisdiction TEXT NOT NULL,
  requirements TEXT NOT NULL, split TEXT NOT NULL DEFAULT 'test', meta TEXT DEFAULT '{}');
CREATE TABLE IF NOT EXISTS drafts (
  draft_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, method TEXT NOT NULL,
  iteration INTEGER NOT NULL, prompt TEXT NOT NULL, output TEXT NOT NULL, model TEXT,
  params TEXT, verification TEXT, hallucination TEXT, timings TEXT,
  show_reports INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL DEFAULT 'pending_review',
  sha256 TEXT, created_at REAL,
  UNIQUE(case_id, method, iteration));
CREATE TABLE IF NOT EXISTS reviews (
  review_id INTEGER PRIMARY KEY AUTOINCREMENT, draft_id INTEGER NOT NULL,
  reviewer TEXT NOT NULL, decision TEXT NOT NULL, final_text TEXT, comments TEXT,
  dispositions TEXT, ratings TEXT, gt_presence TEXT, quality_q REAL, minutes REAL,
  n_edits INTEGER, is_primary INTEGER NOT NULL DEFAULT 1, sha256 TEXT, created_at REAL);
CREATE INDEX IF NOT EXISTS ix_reviews_draft ON reviews(draft_id);
"""

JSON_COLS = {"params", "verification", "hallucination", "timings", "meta",
             "dispositions", "ratings", "gt_presence", "verification_orig", "hallucination_orig"}


def sha256_bundle(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---- helpers
    @staticmethod
    def _row(r: sqlite3.Row | None) -> dict | None:
        if r is None:
            return None
        d = dict(r)
        for k in JSON_COLS & d.keys():
            d[k] = json.loads(d[k]) if d[k] else {}
        return d

    def _rows(self, sql, args=()) -> list[dict]:
        return [self._row(r) for r in self.db.execute(sql, args).fetchall()]

    # ---- cases
    def add_case(self, case_id, contract_type, jurisdiction, requirements, split="test", meta=None):
        self.db.execute("INSERT OR REPLACE INTO cases VALUES (?,?,?,?,?,?)",
                        (case_id, contract_type, jurisdiction, requirements, split,
                         json.dumps(meta or {})))
        self.db.commit()

    def case(self, case_id) -> dict:
        return self._row(self.db.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone())

    def cases(self, split=None) -> list[dict]:
        if split:
            return self._rows("SELECT * FROM cases WHERE split=? ORDER BY case_id", (split,))
        return self._rows("SELECT * FROM cases ORDER BY case_id")

    # ---- drafts
    def add_draft(self, **d) -> int:
        bundle = {k: d.get(k) for k in ("case_id", "method", "iteration", "prompt", "output",
                                        "model", "params", "verification", "hallucination")}
        d["sha256"] = sha256_bundle(bundle)
        d["created_at"] = time.time()
        cols = list(d)
        vals = [json.dumps(d[c]) if c in JSON_COLS else d[c] for c in cols]
        cur = self.db.execute(
            f"INSERT INTO drafts ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
        self.db.commit()
        return cur.lastrowid

    def draft(self, draft_id) -> dict:
        return self._row(self.db.execute("SELECT * FROM drafts WHERE draft_id=?", (draft_id,)).fetchone())

    def drafts(self, method=None, status=None) -> list[dict]:
        sql, args = "SELECT * FROM drafts WHERE 1=1", []
        if method:
            sql += " AND method=?"; args.append(method)
        if status:
            sql += " AND status=?"; args.append(status)
        return self._rows(sql + " ORDER BY draft_id", args)

    def set_status(self, draft_id, status):
        self.db.execute("UPDATE drafts SET status=? WHERE draft_id=?", (status, draft_id))
        self.db.commit()

    def methods(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT method FROM drafts ORDER BY method")]

    # ---- reviews
    def add_review(self, **r) -> int:
        r["sha256"] = sha256_bundle({k: v for k, v in r.items() if k != "created_at"})
        r["created_at"] = time.time()
        cols = list(r)
        vals = [json.dumps(r[c]) if c in JSON_COLS else r[c] for c in cols]
        cur = self.db.execute(
            f"INSERT INTO reviews ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
        self.db.commit()
        return cur.lastrowid

    def reviews(self, draft_id=None, primary_only=True) -> list[dict]:
        sql, args = "SELECT * FROM reviews WHERE 1=1", []
        if draft_id is not None:
            sql += " AND draft_id=?"; args.append(draft_id)
        if primary_only:
            sql += " AND is_primary=1"
        return self._rows(sql + " ORDER BY review_id", args)
