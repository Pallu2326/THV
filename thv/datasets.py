"""Loaders for the public lawyer-annotated contract datasets (no reviewer needed).

CUAD (Hendrycks et al., NeurIPS 2021): 510 commercial contracts from SEC filings,
  41 clause categories labelled by legal experts. CC BY 4.0.
  Get it:  git clone https://github.com/TheAtticusProject/cuad   (data.zip inside)
ContractNLI (Koreeda & Manning, Findings of EMNLP 2021): 607 NDAs, 17 hypotheses
  labelled Entailment / Contradiction / NotMentioned with evidence spans. CC BY 4.0.
  Get it:  https://stanfordnlp.github.io/contract-nli/  (contract-nli.zip)
           or: git clone -b gh-pages https://github.com/stanfordnlp/contract-nli
"""
from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

# CUAD contract-type groups, matched on the agreement type at the end of each title
SERVICE_TYPES = ("SERVICE", "SERVICES", "OUTSOURCING", "CONSULTING", "MAINTENANCE", "HOSTING",
                 "SERVICING", "SUPPORT", "TRANSPORTATION", "DEVELOPMENT")
# "maintenance" agreements that are financial undertakings, not services
FINANCIAL_WORDS = ("CAPITAL", "INCOME", "YIELD", "LIQUIDITY")


@dataclass
class CuadContract:
    id: str
    title: str
    agreement_type: str
    text: str
    split: str                                   # "train" | "test" (official CUAD split)
    labels: dict[str, list[tuple[int, str]]] = field(default_factory=dict)  # cat -> [(start, text)]

    @property
    def is_service(self) -> bool:
        words = self.agreement_type.replace(",", " ").split()
        if any(w in words for w in FINANCIAL_WORDS):
            return False
        return any(w in words for w in SERVICE_TYPES)


def _read_json(path: Path, member: str | None = None):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(member))
            return json.loads(z.read(name))
    return json.loads(path.read_text(encoding="utf-8"))


def _agreement_type(title: str) -> str:
    t = title.upper().strip()
    m = re.search(r"EX-[\w.()\s]+?[-_]([A-Z][A-Z &,/-]*AGREEMENT[A-Z0-9 ]*|[A-Z ]*CONTRACT)\s*\d*$", t)
    if m:
        return re.sub(r"\d+$", "", m.group(1)).strip()
    m = re.search(r"([A-Z][A-Z &,/-]*(AGREEMENT|CONTRACT))", t)
    return m.group(1).strip() if m else t


def load_cuad_descriptions(path: str | Path) -> dict[str, str]:
    """category -> description, from category_descriptions.csv in the CUAD repo."""
    import csv
    p = Path(path)
    f = p / "category_descriptions.csv" if p.is_dir() else p.parent / "category_descriptions.csv"
    if not f.exists():
        return {}
    out = {}
    with open(f, encoding="utf-8-sig", newline="") as fh:
        for row in csv.reader(fh):
            if row and row[0].startswith("Category:"):
                out[row[0].split(":", 1)[1].strip()] = row[1].split(":", 1)[1].strip()
    return out


def load_cuad(path: str | Path) -> list[CuadContract]:
    """path: the CUAD repo folder, its data.zip, or CUADv1.json (+ test.json alongside)."""
    p = Path(path)
    if p.is_dir():
        p = p / "data.zip" if (p / "data.zip").exists() else p / "CUADv1.json"
    full = _read_json(p, "CUADv1.json")["data"]
    if p.suffix == ".zip":
        test = _read_json(p, "test.json")["data"]
    else:
        test = json.loads((p.parent / "test.json").read_text(encoding="utf-8"))["data"]
    test_titles = {d["title"] for d in test}
    out = []
    for d in full:
        para = d["paragraphs"][0]
        labels = {}
        for qa in para["qas"]:
            cat = re.search(r'related to "(.+?)"', qa["question"]).group(1)
            labels[cat] = [(a["answer_start"], a["text"]) for a in qa["answers"]]
        out.append(CuadContract(d["title"], d["title"], _agreement_type(d["title"]),
                                para["context"], "test" if d["title"] in test_titles else "train",
                                labels))
    return out


@dataclass
class NliDoc:
    id: int
    file_name: str
    text: str
    spans: list[str]
    split: str
    labels: dict[str, str]              # hypothesis key -> Entailment | Contradiction | NotMentioned
    evidence: dict[str, list[int]]      # hypothesis key -> span indices


def load_contractnli(path: str | Path) -> tuple[list[NliDoc], dict[str, dict]]:
    """path: folder containing train.json/dev.json/test.json, or contract-nli.zip.
    Returns (documents, hypotheses) where hypotheses = {key: {short_description, hypothesis}}."""
    p = Path(path)
    docs, hyps = [], {}
    for split in ("train", "dev", "test"):
        if p.suffix == ".zip":
            data = _read_json(p, f"/{split}.json")
        else:
            f = p / f"{split}.json"
            if not f.exists():
                f = next(p.rglob(f"{split}.json"))
            data = json.loads(f.read_text(encoding="utf-8"))
        hyps.update(data["labels"])
        for d in data["documents"]:
            ann = d["annotation_sets"][0]["annotations"]
            docs.append(NliDoc(d["id"], d["file_name"], d["text"],
                               [d["text"][a:b] for a, b in d["spans"]], split,
                               {k: v["choice"] for k, v in ann.items()},
                               {k: v["spans"] for k, v in ann.items()}))
    return docs, hyps


def sentence_around(text: str, start: int, span: str, max_chars: int = 600) -> str:
    """Expand an annotated span to its enclosing sentence(s), so that short answers
    (party names, dates) become clause-like text usable as a matching exemplar."""
    end = start + len(span)
    left = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start))
    right_candidates = [i for i in (text.find(". ", end), text.find("\n", end)) if i != -1]
    right = min(right_candidates) if right_candidates else len(text)
    s = text[left + 1: right + 1].strip()
    if len(s) < len(span):
        s = span
    s = re.sub(r"\s+", " ", s)
    return s if len(s) <= max_chars else re.sub(r"\s+", " ", span)[:max_chars]
