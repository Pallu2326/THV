"""Hallucination assessment layer Phi_hal (Section 3.4, Eq. 12-18)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .segment import atomic_statements


@dataclass
class Flag:
    index: int              # position in S_G
    statement: str
    support: float          # supp(s, S_R), Eq. 13
    best_requirement: str


@dataclass
class HallucinationReport:
    n_statements: int       # |S_G|
    flagged: list[Flag]     # H (Eq. 16), template boilerplate already excluded
    n_template: int         # below delta but filtered by IsTemplate
    delta: float

    @property
    def hr(self) -> float:  # Eq. 17, percent
        return 100.0 * len(self.flagged) / self.n_statements if self.n_statements else 0.0

    def to_dict(self) -> dict:
        return {"n_statements": self.n_statements, "n_template": self.n_template,
                "delta": self.delta, "hr": self.hr,
                "flagged": [{"index": f.index, "statement": f.statement,
                             "support": round(f.support, 4),
                             "best_requirement": f.best_requirement} for f in self.flagged]}


def support_scores(S_G: list[str], S_R: list[str], encoder, nli, alpha: float = 0.5,
                   top_k: int | None = 5) -> tuple[np.ndarray, list[int]]:
    """supp(s, S_R) = max_r sim(s,r)^alpha * p_NLI(r entails s)^(1-alpha)  (Eq. 13-14).

    With top_k set, the NLI model is evaluated only on the top_k most similar r for
    each s (a cost-saving approximation; set top_k=None for the exact maximum)."""
    if not S_G:
        return np.zeros(0), []
    if not S_R:
        return np.zeros(len(S_G)), [-1] * len(S_G)
    sim = np.clip(encoder.sim(S_G, S_R), 0.0, 1.0)           # |S_G| x |S_R|
    k = len(S_R) if top_k is None else min(top_k, len(S_R))
    cand = np.argsort(-sim, axis=1)[:, :k]
    prem, hyp, idx = [], [], []
    for i, row in enumerate(cand):
        for r in row:
            prem.append(S_R[r]); hyp.append(S_G[i]); idx.append((i, r))
    p = np.clip(nli.entail_prob(prem, hyp), 0.0, 1.0)
    best = np.zeros(len(S_G)); arg = [-1] * len(S_G)
    for (i, r), pv in zip(idx, p):
        score = (sim[i, r] ** alpha) * (pv ** (1 - alpha))
        if score > best[i] or arg[i] < 0:
            best[i], arg[i] = score, int(r)
    return best, arg


def assess_hallucinations(contract: str, requirements: str, boilerplate: list[str],
                          encoder, nli, delta: float = 0.55, alpha: float = 0.5,
                          template_tau: float = 0.78,
                          top_k: int | None = 5) -> HallucinationReport:
    S_G = atomic_statements(contract)
    S_R = atomic_statements(requirements, drop_headings=False)
    supp, arg = support_scores(S_G, S_R, encoder, nli, alpha, top_k)
    low = [i for i, s in enumerate(supp) if s < delta]
    is_template = set()
    if low and boilerplate:
        tsim = encoder.sim([S_G[i] for i in low], boilerplate).max(axis=1)
        is_template = {i for i, t in zip(low, tsim) if t >= template_tau}
    flagged = [Flag(i, S_G[i], float(supp[i]), S_R[arg[i]] if arg[i] >= 0 else "")
               for i in low if i not in is_template]                       # Eq. 15-16
    return HallucinationReport(len(S_G), flagged, len(is_template), delta)


def har(n_accepted: int, n_flagged: int) -> float | None:
    """Eq. 18. Undefined (None) when nothing was flagged."""
    return 100.0 * n_accepted / n_flagged if n_flagged else None
