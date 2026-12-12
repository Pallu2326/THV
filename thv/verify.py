"""Clause verification layer Phi_ver (Section 3.3, Eq. 6-11)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .clauses import MandatoryClause
from .segment import extract_clauses


@dataclass
class VerificationReport:
    clause_ids: list[str]
    clause_names: list[str]
    verified: list[str]
    missing: list[str]
    best_sim: list[float]           # max_j sim(m_i, e_j) per mandatory clause
    best_match: list[str]           # extracted clause achieving the max
    n_extracted: int
    tau: float
    scored_ids: list[str] | None = None   # expected tier: CCS / CCI denominator
    legal_ids: list[str] | None = None    # legal tier: LRC denominator

    def _scored(self) -> list[str]:
        return self.clause_ids if self.scored_ids is None else self.scored_ids

    @property
    def ccs(self) -> float:         # Eq. 10, in percent, over the expected tier
        ids = self._scored()
        return 100.0 * sum(c in self.verified for c in ids) / len(ids) if ids else 100.0

    @property
    def cci(self) -> float:         # Eq. 11, in [0, 1], over the expected tier
        ids = set(self._scored())
        vals = [s for c, s in zip(self.clause_ids, self.best_sim) if c in ids]
        return float(np.mean(np.clip(vals, 0.0, 1.0))) if vals else 1.0

    @property
    def lrc(self) -> float | None:  # Legal Requirement Coverage, percent
        if not self.legal_ids:
            return None
        return 100.0 * sum(c in self.verified for c in self.legal_ids) / len(self.legal_ids)

    def to_dict(self) -> dict:
        return {"clause_ids": self.clause_ids, "clause_names": self.clause_names,
                "verified": self.verified, "missing": self.missing,
                "best_sim": [round(x, 4) for x in self.best_sim],
                "best_match": self.best_match, "n_extracted": self.n_extracted,
                "tau": self.tau, "scored_ids": self._scored(), "legal_ids": self.legal_ids or [],
                "ccs": self.ccs, "cci": self.cci, "lrc": self.lrc}


def verify_clauses(contract: str, mandatory: list[MandatoryClause], encoder,
                   tau: float | dict = 0.78, use_exemplars: bool = True,
                   default_tau: float | None = None) -> VerificationReport:
    """Deterministic: same contract, same M_{C,J}, same encoder -> same report.
    tau is one global threshold, or {clause_id: threshold} with default_tau for
    clauses not in the dict (per-category thresholds from `thv bench`)."""
    def tau_of(m):
        if isinstance(tau, dict):
            return tau.get(m.id, default_tau if default_tau is not None else 0.78)
        return tau
    extracted = extract_clauses(contract, encoder)
    ids = [m.id for m in mandatory]
    names = [m.name for m in mandatory]
    scored = [m.id for m in mandatory if m.tier in ("expected", "both")]
    legal = [m.id for m in mandatory if m.tier in ("legal", "both")]
    if not extracted:
        return VerificationReport(ids, names, [], ids[:], [0.0] * len(ids), [""] * len(ids), 0,
                                  tau if not isinstance(tau, dict) else dict(tau), scored, legal)
    # Each clause is represented by its canonical text plus any real exemplars; its
    # similarity to an extracted clause is the max over these representations.
    keys, owner = [], []
    for i, m in enumerate(mandatory):
        for t in (m.canonical, *(m.exemplars if use_exemplars else ())):
            keys.append(t); owner.append(i)
    K = encoder.sim(keys, extracted)                               # |keys| x |E|
    owner = np.asarray(owner)
    S = np.full((len(mandatory), len(extracted)), -1.0)
    for i in range(len(mandatory)):
        S[i] = K[owner == i].max(axis=0)
    j = S.argmax(axis=1)
    best = S[np.arange(len(mandatory)), j]
    verified = [m.id for m, s in zip(mandatory, best) if s >= tau_of(m)]     # Eq. 8-9
    missing = [m.id for m in mandatory if m.id not in verified]
    rep_tau = {m.id: tau_of(m) for m in mandatory} if isinstance(tau, dict) else tau
    return VerificationReport(ids, names, verified, missing, [float(x) for x in best],
                              [extracted[k] for k in j], len(extracted), rep_tau, scored, legal)


def sweep_tau(contracts: list[str], mandatory_sets: list[list[MandatoryClause]],
              gold: list[dict[str, bool]], encoder,
              grid=tuple(round(0.60 + 0.02 * i, 2) for i in range(16))) -> list[dict]:
    """Section 4.4: choose tau on the development split by verifier F1 against expert
    clause-presence labels. 'Positive' = clause present."""
    sims = []
    for c, ms in zip(contracts, mandatory_sets):
        rep = verify_clauses(c, ms, encoder, tau=0.0)
        sims.append(dict(zip(rep.clause_ids, rep.best_sim)))
    rows = []
    for t in grid:
        tp = fp = fn = tn = 0
        for s, g in zip(sims, gold):
            for cid, present in g.items():
                pred = s.get(cid, 0.0) >= t
                tp += pred and present
                fp += pred and not present
                fn += (not pred) and present
                tn += (not pred) and (not present)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"tau": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": p, "recall": r, "f1": f1})
    return rows
