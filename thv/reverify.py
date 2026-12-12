"""Re-score drafts that are already in the database, without calling the LLM again.

Generating a draft is the expensive step; clause verification and hallucination
assessment can be recomputed at any time. `thv reverify` applies the thresholds
that `thv bench` tuned on dev data (thresholds.json) to every stored draft. The
first time it runs on a database, it keeps each draft's original scores in
`verification_orig` / `hallucination_orig`, so the change is auditable.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .clauses import ClauseRepository
from .config import THVConfig
from .hallucination import assess_hallucinations
from .store import Store
from .verify import verify_clauses


def _ensure_columns(store: Store):
    cols = {r[1] for r in store.db.execute("PRAGMA table_info(drafts)")}
    for c in ("verification_orig", "hallucination_orig"):
        if c not in cols:
            store.db.execute(f"ALTER TABLE drafts ADD COLUMN {c} TEXT")
    store.db.commit()


def reverify(store: Store, repo: ClauseRepository, encoder, nli, cfg: THVConfig,
             thresholds_file: str | Path, hallucination: bool = True, log=print) -> dict:
    _ensure_columns(store)
    fhash = hashlib.sha256(Path(thresholds_file).read_bytes()).hexdigest()[:16]
    drafts = store.drafts()
    changed_ccs, n = 0, 0
    for i, d in enumerate(drafts, 1):
        case = store.case(d["case_id"])
        trig = (case.get("meta") or {}).get("triggers")
        mand = repo.mandatory(case["contract_type"], case["jurisdiction"], trig)
        ver = verify_clauses(d["output"], mand, encoder, cfg.tau_per_category or cfg.tau,
                             cfg.use_exemplars, cfg.tau).to_dict()
        hal = d["hallucination"]
        if hallucination:
            hal = assess_hallucinations(d["output"], case["requirements"], repo.boilerplate, encoder, nli,
                                        cfg.delta, cfg.alpha, cfg.template_tau, cfg.nli_top_k).to_dict()
        old = d["verification"]
        changed_ccs += abs(old.get("ccs", 0) - ver["ccs"]) > 1e-9
        params = d.get("params") or {}
        params["reverified"] = {"thresholds_sha256_16": fhash, "use_exemplars": cfg.use_exemplars,
                                "alpha": cfg.alpha, "delta": cfg.delta,
                                "per_category_tau": bool(cfg.tau_per_category)}
        store.db.execute(
            "UPDATE drafts SET verification_orig = COALESCE(verification_orig, verification), "
            "hallucination_orig = COALESCE(hallucination_orig, hallucination), "
            "verification = ?, hallucination = ?, params = ? WHERE draft_id = ?",
            (json.dumps(ver), json.dumps(hal), json.dumps(params), d["draft_id"]))
        n += 1
        if i % 25 == 0:
            store.db.commit()
            log(f"[reverify] {i}/{len(drafts)} drafts")
    store.db.commit()
    return {"drafts": n, "ccs_changed": changed_ccs, "thresholds_sha256_16": fhash}
