"""Human-in-the-loop decision records (Section 3.5, Eq. 19-22)."""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field

from .segment import split_sentences

APPROVE, APPROVE_WITH_MOD, REJECT = "Approve", "ApproveWithMod", "Reject"
DECISIONS = (APPROVE, APPROVE_WITH_MOD, REJECT)


@dataclass
class ReviewInput:
    reviewer: str
    decision: str                                  # d_e, Eq. 19
    final_text: str | None = None                  # expert-edited draft (ApproveWithMod)
    comments: str = ""                             # feedback for regeneration (Reject)
    dispositions: dict = field(default_factory=dict)   # flag index -> "acc" | "rej"
    ratings: dict = field(default_factory=dict)        # clause id -> [c1..c4], each 0-4
    gt_presence: dict = field(default_factory=dict)    # clause id -> bool (expert ground truth)
    quality_q: float | None = None                     # overall quality 0-100 (calibration)
    minutes: float | None = None
    is_primary: bool = True                            # False for the 10% second reviews

    def validate(self, n_flags: int, clause_ids: list[str]):
        if self.decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        for k, v in self.dispositions.items():
            if v not in ("acc", "rej") or not (0 <= int(k) < 10**9):
                raise ValueError("dispositions must map flag index -> 'acc' | 'rej'")
        for cid, crit in self.ratings.items():
            if len(crit) != 4 or any(not (0 <= int(x) <= 4) for x in crit):
                raise ValueError(f"rating for {cid} must be four integers in 0..4")
        if self.quality_q is not None and not (0 <= self.quality_q <= 100):
            raise ValueError("quality_q must be in [0, 100]")


def clause_validity(criteria: list[int]) -> float:
    """v_e(m_i): mean of the four Likert criteria (0-4), normalised to [0, 1]."""
    return sum(int(c) for c in criteria) / (4.0 * len(criteria))


def count_edits(original: str, edited: str | None, trivial_ratio: float = 0.97) -> int:
    """|Delta|: substantive sentence-level additions, removals and rewrites (Eq. 22).

    A rewritten sentence whose character similarity to the original is at least
    `trivial_ratio` is treated as a trivial typographic fix and not counted."""
    if edited is None or edited.strip() == original.strip():
        return 0
    a, b = split_sentences(original), split_sentences(edited)
    n = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "insert":
            n += j2 - j1
        elif op == "delete":
            n += i2 - i1
        elif op == "replace":
            olds, news = a[i1:i2], b[j1:j2]
            for k in range(max(len(olds), len(news))):
                if k < len(olds) and k < len(news):
                    r = difflib.SequenceMatcher(a=olds[k], b=news[k]).ratio()
                    n += r < trivial_ratio
                else:
                    n += 1
    return n
