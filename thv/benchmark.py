"""Requirement-document benchmark (Section 4.1).

`scenario_cases` builds requirement documents from a scenario library (industry,
parties, jurisdiction, term, value). The paper combines these with narratives taken
from public contracts and anonymised legal-aid cases; add those by editing the JSONL
this writes, or load your own file with `load_cases`. Requirement authors should not
see the clause repository (Section 4.1, first precaution)."""
from __future__ import annotations

import json
import random
from pathlib import Path

INDUSTRIES = ["software", "pharmaceuticals", "logistics", "fintech", "manufacturing",
              "healthcare services", "e-commerce", "renewable energy", "education technology",
              "media production"]
CITIES = {"IN": ["Bengaluru", "Mumbai", "Pune", "Hyderabad"],
          "US": ["New York", "Austin", "Boston", "Seattle"],
          "UK": ["London", "Manchester", "Leeds", "Bristol"],
          "EU": ["Berlin", "Amsterdam", "Paris", "Dublin"]}
CURRENCY = {"IN": "INR", "US": "USD", "UK": "GBP", "EU": "EUR"}
ROLES = ["Senior Software Engineer", "Data Analyst", "Operations Manager", "Sales Lead",
         "Product Designer", "Quality Assurance Specialist"]


def _req_nda(r, j, ind):
    a, b = f"{ind} company in {r.choice(CITIES[j])}", f"prospective partner in {r.choice(CITIES[j])}"
    yrs = r.choice([1, 2, 3, 5])
    mutual = r.choice(["mutual", "one-way (disclosing party: the first party)"])
    trig = {"personal_data": False, "ip_created": False, "probation_agreed": False,
            "independent_contractor": False}
    return trig, (f"Contract type: Non-Disclosure Agreement ({mutual}).\n"
            f"Disclosing/receiving parties: a {a} and a {b}. Names to be confirmed.\n"
            f"Purpose: evaluating a possible {r.choice(['joint venture', 'supply arrangement', 'technology licence', 'acquisition'])}.\n"
            f"Confidential information includes business plans, pricing and technical data.\n"
            f"Confidentiality must last {yrs} years after disclosure.\n"
            f"Information may be shared with professional advisers under equivalent duties.")


def _req_sa(r, j, ind):
    fee = r.choice([25000, 60000, 120000, 400000]) * (80 if j == "IN" else 1)
    months = r.choice([6, 12, 24])
    service = r.choice(['cloud migration', 'payroll processing', 'marketing analytics',
                        'facility maintenance', 'clinical data management'])
    trig = {"personal_data": service != "facility maintenance", "ip_created": True,
            "probation_agreed": False, "independent_contractor": True}
    return trig, (f"Contract type: Service Agreement.\n"
            f"Client: a {ind} business in {r.choice(CITIES[j])}. Provider: an independent services firm.\n"
            f"Services: {service}.\n"
            f"Term: {months} months from signing. Fee: {CURRENCY[j]} {fee:,} payable "
            f"{r.choice(['monthly in arrears', 'in two milestones', 'quarterly in advance'])}.\n"
            f"Provider keeps ownership of its pre-existing tools; deliverables belong to the client.\n"
            f"Service levels: {r.choice(['99.5% availability', 'response within 4 business hours', 'monthly reporting'])}.")


def _req_ec(r, j, ind):
    pay = r.choice([1200000, 2400000, 3600000]) if j == "IN" else r.choice([55000, 85000, 120000])
    trig = {"personal_data": True, "ip_created": True, "probation_agreed": True,
            "independent_contractor": False}
    return trig, (f"Contract type: Employment Contract.\n"
            f"Employer: a {ind} company in {r.choice(CITIES[j])}. Employee: name to be confirmed.\n"
            f"Role: {r.choice(ROLES)}, full time, starting on a date to be confirmed.\n"
            f"Annual salary: {CURRENCY[j]} {pay:,}, paid monthly.\n"
            f"Probation: {r.choice([3, 6])} months. Place of work: {r.choice(['office', 'hybrid', 'remote'])}.\n"
            f"Inventions made in the course of employment belong to the employer.\n"
            f"Annual leave: {r.choice([20, 24, 25, 30])} days.")


BUILDERS = {"NDA": _req_nda, "Service Agreement": _req_sa, "Employment Contract": _req_ec}


def scenario_cases(per_cell: int = 250, jurisdictions=("IN", "US", "UK", "EU"),
                   dev_per_cell: int = 0, seed: int = 42) -> list[dict]:
    """per_cell documents for every (contract type, jurisdiction) pair. 250 per cell
    gives the paper's 3,000 test cases. dev_per_cell adds a separate development
    split (the paper uses 200 dev contracts in total).

    Each case carries meta.triggers, which decide whether conditional clauses (data
    protection, IP, probation, contractor status) apply to it. If you edit a
    requirement document, update its triggers to match."""
    r = random.Random(seed)
    out = []
    for ct, build in BUILDERS.items():
        for j in jurisdictions:
            for split, n in (("test", per_cell), ("dev", dev_per_cell)):
                for i in range(n):
                    cid = f"{split}-{ct.split()[0][:3].upper()}-{j}-{i:04d}"
                    trig, req = build(r, j, r.choice(INDUSTRIES))
                    out.append({"case_id": cid, "contract_type": ct, "jurisdiction": j,
                                "requirements": req, "split": split, "meta": {"triggers": trig}})
    return out


def write_jsonl(cases: list[dict], path: str | Path):
    with open(path, "w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_cases(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]
