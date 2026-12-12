"""Derive the clause repository from lawyer-annotated public data (no reviewer needed).

A clause is 'expected' for a contract type when it is present in at least
`threshold` of real contracts of that type:
  NDA                ContractNLI: hypothesis topic addressed (Entailment or
                     Contradiction) in >= threshold of the 607 NDAs; optionally plus
                     general CUAD categories present in >= threshold of all 510 contracts.
  Service Agreement  CUAD: category annotated in >= threshold of service-type
                     contracts (outsourcing, services, consulting, maintenance,
                     hosting, development, transportation, ...).
Matching exemplars are real annotated clause text from the TRAIN splits only, so
the official test splits stay untouched for `thv bench-*`.
There is no 'legal' tier: these datasets record practice, not legal requirements.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path

import yaml

from .datasets import (load_contractnli, load_cuad, load_cuad_descriptions,
                       sentence_around)

SKIP_CUAD = {"Document Name"}       # a title, not a clause
GENERAL_CUAD = ("Parties", "Agreement Date", "Effective Date", "Governing Law",
                "Expiration Date", "Anti-Assignment")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _sha(path: Path) -> str | None:
    p = Path(path)
    if p.is_dir():
        for name in ("data.zip", "contract-nli.zip"):
            if (p / name).exists():
                p = p / name
                break
        else:
            return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cuad_rates(contracts, subset=None) -> dict[str, float]:
    cs = [c for c in contracts if subset is None or subset(c)]
    cats = sorted({k for c in cs for k in c.labels})
    return {k: sum(bool(c.labels.get(k)) for c in cs) / len(cs) for k in cats}, len(cs)


def cnli_rates(docs) -> tuple[dict[str, float], dict[str, float]]:
    keys = sorted({k for d in docs for k in d.labels})
    mentioned = {k: sum(d.labels[k] != "NotMentioned" for d in docs) / len(docs) for k in keys}
    entailed = {k: sum(d.labels[k] == "Entailment" for d in docs) / len(docs) for k in keys}
    return mentioned, entailed


def derive_repository(cuad_path, cnli_path, threshold: float = 0.5, k_exemplars: int = 8,
                      nda_general: bool = True, jurisdictions=("US", "UK", "IN"),
                      seed: int = 42) -> tuple[dict, dict]:
    rng = random.Random(seed)
    cuad = load_cuad(cuad_path)
    desc = load_cuad_descriptions(cuad_path)
    docs, hyps = load_contractnli(cnli_path)
    svc_rates, n_svc = cuad_rates(cuad, lambda c: c.is_service)
    all_rates, n_all = cuad_rates(cuad)
    ment, ent = cnli_rates(docs)

    cats, report = {}, {"service_cuad": [], "nda_cnli": [], "nda_cuad_general": []}

    def cuad_category(cat: str, rate: float, scope: str):
        cid = slug(cat)
        if cid in cats:
            return cid
        pool = [c for c in cuad if c.split == "train" and c.labels.get(cat)]
        pool.sort(key=lambda c: (not c.is_service, c.id))
        ex = []
        for c in pool:
            start, txt = c.labels[cat][0]
            ex.append(sentence_around(c.text, start, txt))
        ex = list(dict.fromkeys(e for e in ex if len(e.split()) >= 4))
        head, rest = ex[: k_exemplars // 2], ex[k_exemplars // 2:]
        ex = head + rng.sample(rest, min(len(rest), k_exemplars - len(head)))
        d = desc.get(cat, cat)
        cats[cid] = {"name": cat, "canonical": d, "template": f"Include a clause covering: {d}",
                     "trigger": "always", "exemplars": ex,
                     "source": f"CUAD category '{cat}'",
                     "presence_rate": {scope: round(rate, 4)}}
        return cid

    def cnli_category(key: str, rate: float):
        h = hyps[key]
        cid = "nda_" + slug(h["short_description"])
        ex = []
        for d in docs:
            if d.split == "train" and d.labels[key] != "NotMentioned":
                ex += [re.sub(r"\s+", " ", d.spans[i]).strip() for i in d.evidence[key][:1]]
        ex = list(dict.fromkeys(e for e in ex if len(e.split()) >= 5))
        ex = rng.sample(ex, min(k_exemplars, len(ex)))
        cats[cid] = {"name": h["short_description"], "canonical": h["hypothesis"],
                     "template": f"Address {h['short_description'].lower()} "
                                 f"(for example: {h['hypothesis'].rstrip('.')}, or its opposite, as the parties agree).",
                     "trigger": "always", "exemplars": ex,
                     "source": f"ContractNLI hypothesis {key}",
                     "presence_rate": {"ContractNLI NDAs (mentioned)": round(rate, 4)}}
        return cid

    svc_ids = []
    for cat, r in sorted(svc_rates.items(), key=lambda x: -x[1]):
        report["service_cuad"].append({"category": cat, "rate": r, "expected": r >= threshold and cat not in SKIP_CUAD})
        if r >= threshold and cat not in SKIP_CUAD:
            svc_ids.append(cuad_category(cat, r, f"CUAD service-type (n={n_svc})"))
    nda_ids = []
    if nda_general:
        for cat in GENERAL_CUAD:
            r = all_rates.get(cat, 0.0)
            report["nda_cuad_general"].append({"category": cat, "rate": r, "expected": r >= threshold})
            if r >= threshold:
                cid = cuad_category(cat, r, f"CUAD all contracts (n={n_all})")
                cats[cid]["presence_rate"][f"CUAD all contracts (n={n_all})"] = round(r, 4)
                nda_ids.append(cid)
    for key, r in sorted(ment.items(), key=lambda x: -x[1]):
        report["nda_cnli"].append({"hypothesis": key, "name": hyps[key]["short_description"],
                                   "mentioned": r, "entailed": ent[key], "expected": r >= threshold})
        if r >= threshold:
            nda_ids.append(cnli_category(key, r))

    reqs = {"NDA": {j: {"expected": nda_ids, "legal": []} for j in jurisdictions},
            "Service Agreement": {j: {"expected": svc_ids, "legal": []} for j in jurisdictions}}
    jur_names = {"US": ("United States (New York)", "laws of the State of New York"),
                 "UK": ("United Kingdom (England and Wales)", "laws of England and Wales"),
                 "IN": ("India", "laws of India"), "EU": ("European Union", "laws of the stated EU Member State")}
    data = {
        "version": 2,
        "status": "DATA-DERIVED",
        "provenance": {
            "method": (f"A clause is expected for a contract type when it is present in at least "
                       f"{threshold:.0%} of real contracts of that type in lawyer-annotated public datasets. "
                       f"Exemplars are annotated clause text from the train splits only."),
            "threshold": threshold,
            "datasets": {
                "CUAD": {"citation": "Hendrycks et al., CUAD: An Expert-Annotated NLP Dataset for Legal "
                                     "Contract Review, NeurIPS 2021", "licence": "CC BY 4.0",
                         "contracts": n_all, "service_type_contracts": n_svc,
                         "sha256": _sha(Path(cuad_path))},
                "ContractNLI": {"citation": "Koreeda & Manning, ContractNLI: A Dataset for Document-level "
                                            "Natural Language Inference for Contracts, Findings of EMNLP 2021",
                                "licence": "CC BY 4.0", "documents": len(docs),
                                "sha256": _sha(Path(cnli_path))}},
            "nda_includes_general_cuad_categories": nda_general,
            "limitations": [
                "Source contracts are mostly US (SEC filings); the same lists are used for every jurisdiction.",
                "CUAD has no confidentiality, payment, force majeure or dispute-resolution categories, so they "
                "cannot appear in the service-agreement list.",
                "There is no legal-requirement tier; these datasets record drafting practice, not law.",
                "Employment contracts are out of scope (no comparable public annotated corpus).",
            ],
        },
        "categories": cats,
        "requirements": reqs,
        "jurisdictions": {j: {"name": jur_names[j][0], "governing_law": jur_names[j][1]} for j in jurisdictions},
        "boilerplate": [],
    }
    return data, report


def write_repository(data: dict, out: str | Path):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("# Data-derived clause repository. Written by `thv derive-clauses`.\n"
                         + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100),
                         encoding="utf-8")


def report_markdown(report: dict, threshold: float) -> str:
    lines = [f"# Clause prevalence in lawyer-annotated contracts (threshold {threshold:.0%})\n",
             "## Service agreements (CUAD, service-type contracts)\n",
             "| Category | Present in | Expected |", "|---|---|---|"]
    lines += [f"| {r['category']} | {100 * r['rate']:.1f}% | {'yes' if r['expected'] else ''} |"
              for r in report["service_cuad"]]
    lines += ["", "## NDAs (ContractNLI)\n", "| Hypothesis | Topic | Addressed in | Entailed in | Expected |",
              "|---|---|---|---|---|"]
    lines += [f"| {r['hypothesis']} | {r['name']} | {100 * r['mentioned']:.1f}% | {100 * r['entailed']:.1f}% | "
              f"{'yes' if r['expected'] else ''} |" for r in report["nda_cnli"]]
    if report["nda_cuad_general"]:
        lines += ["", "## General clauses added to NDAs (CUAD, all contracts)\n", "| Category | Present in | Expected |",
                  "|---|---|---|"]
        lines += [f"| {r['category']} | {100 * r['rate']:.1f}% | {'yes' if r['expected'] else ''} |"
                  for r in report["nda_cuad_general"]]
    return "\n".join(lines) + "\n"
