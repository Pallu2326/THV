"""Clause repository M_{C,J}.

Two schemas are supported:

v1 (starter): base clause list per contract type + jurisdiction overlays. Every
    listed clause is both drafted and scored.

v2 (lawyer-validated, written by `thv import-validation`): two tiers per contract
    type and jurisdiction,
      expected - clauses a competent lawyer expects in a professionally complete
                 draft; CCS is computed against these
      legal    - clauses / particulars required by law; reported separately as
                 Legal Requirement Coverage (LRC)
    plus optional triggers: a conditional clause is only drafted and scored for a
    case whose metadata sets that trigger (e.g. personal_data: true).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_REPO = Path(__file__).parent / "data" / "clause_repository.yaml"          # active (data-derived)
STARTER_REPO = Path(__file__).parent / "data" / "clause_repository_starter_v1.yaml"

# Case-level triggers for conditional clauses (set in each case's meta.triggers)
TRIGGERS = {
    "always": "Applies to every contract of this type",
    "personal_data": "Personal data is processed under the contract",
    "ip_created": "Work product / intellectual property is created, modified or licensed",
    "probation_agreed": "A probation period is agreed",
    "independent_contractor": "The engagement is intended as an independent-contractor relationship",
}


@dataclass(frozen=True)
class MandatoryClause:
    id: str
    name: str
    canonical: str      # matching key for the verifier (Eq. 8)
    template: str       # instruction enumerated in phi_clauses (Eq. 4)
    tier: str = "expected"   # "expected", "legal" or "both"
    exemplars: tuple = ()    # real clause texts; matching uses max similarity over all


class ClauseRepository:
    def __init__(self, data: dict):
        self.data = data
        self.categories = data["categories"]
        self.jurisdictions = data["jurisdictions"]
        self.boilerplate: list[str] = list(data.get("boilerplate", []))
        self.v2 = "requirements" in data
        if self.v2:
            self.contract_types = {ct: None for ct in data["requirements"]}
        else:
            self.contract_types = data["contract_types"]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "ClauseRepository":
        p = Path(path) if path else DEFAULT_REPO
        return cls(yaml.safe_load(p.read_text(encoding="utf-8")))

    def jurisdiction_name(self, j: str) -> str:
        return self.jurisdictions[j].get("name", j)

    def _check(self, contract_type: str, jurisdiction: str):
        if contract_type not in self.contract_types:
            raise KeyError(f"Unknown contract type {contract_type!r}")
        if jurisdiction not in self.jurisdictions:
            raise KeyError(f"Unknown jurisdiction {jurisdiction!r}")

    def _applies(self, cid: str, triggers: dict | None) -> bool:
        trig = self.categories[cid].get("trigger", "always") or "always"
        if trig == "always" or triggers is None:
            return True
        return bool(triggers.get(trig, False))

    def _clause(self, cid: str, jurisdiction: str, tier: str) -> MandatoryClause:
        cat = self.categories[cid]
        canonical, template = cat["canonical"], cat["template"]
        law = self.jurisdictions[jurisdiction].get("governing_law")
        if cid == "governing_law" and law:
            canonical = f"This agreement shall be governed by and construed in accordance with the {law}."
            template = f"State that the agreement is governed by the {law}."
        return MandatoryClause(cid, cat["name"], canonical, template, tier,
                               tuple(cat.get("exemplars", ()) or ()))

    def tiers(self, contract_type: str, jurisdiction: str,
              triggers: dict | None = None) -> tuple[list[str], list[str]]:
        """(expected ids, legal ids) for (C, J), after applying the case's triggers.
        triggers=None means 'apply every conditional clause'."""
        self._check(contract_type, jurisdiction)
        if self.v2:
            req = self.data["requirements"][contract_type][jurisdiction]
            exp = [c for c in req.get("expected", []) if self._applies(c, triggers)]
            leg = [c for c in req.get("legal", []) if self._applies(c, triggers)]
            return exp, leg
        overlay = self.jurisdictions[jurisdiction]
        ids = list(self.contract_types[contract_type])
        for extra in (overlay.get("add") or {}).get(contract_type, []):
            if extra not in ids:
                ids.append(extra)
        return ids, []

    def mandatory(self, contract_type: str, jurisdiction: str,
                  triggers: dict | None = None) -> list[MandatoryClause]:
        """Clauses to draft and verify: the expected tier plus any legally required
        clause not already in it. Each carries its tier."""
        exp, leg = self.tiers(contract_type, jurisdiction, triggers)
        out = []
        for cid in list(dict.fromkeys(exp + leg)):
            tier = "both" if (cid in exp and cid in leg) else ("expected" if cid in exp else "legal")
            out.append(self._clause(cid, jurisdiction, tier))
        return out

    def snippets(self) -> list[str]:
        """Clause snippets for the RAG baseline index (templates + canonical texts).

        The paper's index holds 18,400 snippets; supply a larger corpus with
        `Retriever(snippets, encoder)` for a faithful reproduction.
        """
        out = []
        for cat in self.categories.values():
            out += [cat["canonical"], cat["template"]]
        return out + self.boilerplate
