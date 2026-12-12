"""Text segmentation: clause extraction E (Eq. 6) and atomic statements psi_atom (Eq. 12)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_ABBREV = ["e.g.", "i.e.", "etc.", "Inc.", "Ltd.", "Pvt.", "Co.", "No.", "Sec.", "Art.",
           "Mr.", "Ms.", "Dr.", "v.", "vs.", "St.", "U.S.", "U.K.", "Corp.", "cl."]

_HEADING = re.compile(
    r"""^\s*(?:
        (?:\#{1,6}\s+.+)                                      # markdown heading
      | (?:(?:ARTICLE|Article|SECTION|Section|CLAUSE|Clause)\s+[\dIVXLC]+[.:\-–—]?\s*.*)
      | (?:\d{1,2}(?:\.\d{1,2})*[.)]?\s+[A-Z][A-Za-z ,&/'\-]{1,80})   # "3. Confidentiality"
      | (?:[A-Z][A-Z0-9 ,&/'\-]{3,80})                       # ALL CAPS line
    )\s*:?\s*$""", re.X)


def split_sentences(text: str) -> list[str]:
    protected = text
    for i, a in enumerate(_ABBREV):
        protected = protected.replace(a, a.replace(".", f"<DOT{i}>"))
    protected = re.sub(r"(\d)\.(\d)", r"\1<NUMDOT>\2", protected)
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])|\n{2,}", protected)
    out = []
    for p in parts:
        p = p.replace("<NUMDOT>", ".")
        for i, a in enumerate(_ABBREV):
            p = p.replace(a.replace(".", f"<DOT{i}>"), a)
        p = re.sub(r"\s+", " ", p).strip()
        if p:
            out.append(p)
    return out


def is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 100:
        return False
    if s.endswith(".") and not re.match(r"^\d+(\.\d+)*\.\s*\S", s):
        # sentences end with a period; numbered headings like "3." are allowed
        return False
    return bool(_HEADING.match(s))


@dataclass
class Segment:
    heading: str
    text: str
    start_line: int

    @property
    def full(self) -> str:
        return (self.heading + ". " + self.text).strip(". ") if self.heading else self.text


def sections(contract: str) -> list[Segment]:
    """Regex-driven section-heading detection."""
    lines = contract.splitlines()
    segs, head, buf, start = [], "", [], 0
    for i, line in enumerate(lines):
        if is_heading(line):
            if buf or head:
                segs.append(Segment(head, " ".join(buf).strip(), start))
            head, buf, start = re.sub(r"^[#\s]+", "", line.strip()).rstrip(":"), [], i
        elif line.strip():
            buf.append(line.strip())
    if buf or head:
        segs.append(Segment(head, " ".join(buf).strip(), start))
    return [s for s in segs if s.text or s.heading]


def semantic_split(sentences: list[str], emb: np.ndarray, min_len: int = 2) -> list[list[str]]:
    """TextTiling-style boundary segmentation: cut where adjacent-sentence similarity
    falls more than one standard deviation below the mean."""
    if len(sentences) < 2 * min_len:
        return [sentences]
    sims = np.sum(emb[:-1] * emb[1:], axis=1)
    cut = sims.mean() - sims.std()
    groups, cur = [], [sentences[0]]
    for s, sim in zip(sentences[1:], sims):
        if sim < cut and len(cur) >= min_len:
            groups.append(cur)
            cur = []
        cur.append(s)
    groups.append(cur)
    return groups


def extract_clauses(contract: str, encoder, long_section: int = 6) -> list[str]:
    """Hybrid extractor: each headed section, plus semantic sub-segments of long
    sections, plus single paragraphs inside sections. Including sub-segments lets a
    clause embedded inside another section (e.g. force majeure inside liability)
    still be matched on its own."""
    cands: list[str] = []
    for seg in sections(contract):
        if not seg.text and not seg.heading:
            continue
        cands.append(seg.full)
        sents = split_sentences(seg.text)
        if len(sents) >= long_section:
            for g in semantic_split(sents, encoder.encode(sents)):
                cands.append(" ".join(g))
        elif len(sents) > 1:
            cands.extend(sents)
    return list(dict.fromkeys(c for c in cands if c.strip()))


def atomic_statements(text: str, drop_headings: bool = True) -> list[str]:
    """psi_atom: sentence split, then isolate compound clauses at semicolons and
    enumerations such as '(a) ... (b) ...'."""
    lines = [l.strip() for l in text.splitlines()]
    if drop_headings:
        lines = ["" if is_heading(l) else l for l in lines]
    units, buf = [], []
    for l in lines:
        listy = bool(re.match(r"^([-*•]|\(?[a-z0-9]{1,3}[.)])\s+|^[A-Z][\w /&-]{1,30}:\s", l))
        if not l or listy:
            if buf:
                units.append(" ".join(buf))
                buf = []
            if listy:
                units.append(re.sub(r"^([-*•]|\(?[a-z0-9]{1,3}[.)])\s+", "", l))
        else:
            buf.append(l)
    if buf:
        units.append(" ".join(buf))
    out = []
    for unit in units:
        for s in split_sentences(unit):
            pieces = re.split(r";\s+|\s+\((?:[a-h]|i{1,3}|iv|v)\)\s+", s)
            for p in pieces:
                p = p.strip(" ;:,")
                if len(re.findall(r"[A-Za-z]{2,}", p)) >= 3:
                    out.append(p)
    return out
