"""Lawyer validation of the two-tier clause repository.

  thv export-validation --out THV_Clause_Validation.xlsx
      Form pre-filled with the AI-assisted draft (data/clause_repository_draft_v2.yaml).
      The lawyer agrees with or corrects every row, ticks it as checked, and signs off.
  thv import-validation --form THV_Clause_Validation_signed.xlsx
      Refuses incomplete forms (missing sign-off, unchecked rows, undecided candidates).
      Writes the validated v2 repository to data/clause_repository.yaml (old file kept
      as .bak), including the reviewer record and a hash of the signed form.
"""
from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import yaml
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .clauses import DEFAULT_REPO, TRIGGERS

DRAFT_REPO = Path(__file__).parent / "data" / "clause_repository_draft_v2.yaml"
YELLOW = PatternFill("solid", fgColor="FFF2CC")
GREY = PatternFill("solid", fgColor="EDEDED")
BLUE = PatternFill("solid", fgColor="DDEBF7")
RED = PatternFill("solid", fgColor="FCE4D6")
BOLD = Font(bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="top", wrap_text=True)
THIN = Border(left=Side(style="thin", color="BFBFBF"))

SIGNOFF_FIELDS = ["Full name", "Bar Council enrolment number", "Bar Council / State",
                  "Years of contract-drafting experience", "Jurisdictions of practice",
                  "Date of review", "Declaration (type YES)", "Signature (type your full name)"]
DECLARATION = ("I have personally reviewed every row of this form. Where I left a 'Your answer' "
               "cell blank, I agree with the draft answer shown next to it. Where I entered an "
               "answer, it replaces the draft. I understand the draft was prepared with AI "
               "assistance and that this form will be described in a research paper as "
               "reviewed and approved by me.")

README = [
    ("THV CLAUSE VALIDATION FORM", BOLD),
    ("", None),
    ("What this is", BOLD),
    ("A research study tests an AI system that drafts contracts. The system checks each draft against a list of", None),
    ("clauses. This form contains a DRAFT of that list, prepared with AI assistance. It has not been checked by a", None),
    ("lawyer. Your review is what makes it usable. Please check every row; the draft may contain legal errors.", None),
    ("", None),
    ("Two questions for each clause, for each contract type and jurisdiction", BOLD),
    ("  Legally required?  Must the contract (or accompanying written particulars) contain it by law?", None),
    ("  Expected?          Would a competent lawyer expect it in a professionally complete draft of this type,", None),
    ("                     even if the law does not require it?", None),
    ("", None),
    ("How to fill it in", BOLD),
    ("  Grey cells show the draft answer. Yellow cells are yours.", None),
    ("  Agree with the draft: leave the yellow cell blank.  Disagree: enter Yes or No.", None),
    ("  Mark 'Row checked' = Yes on every row once you have considered it. The form is rejected if any row is unchecked.", None),
    ("  Blue rows are candidate clauses with no draft answer: please answer every yellow cell on those rows.", None),
    ("  Red text under 'Points to decide' highlights problems found in the draft.", None),
    ("  'Applies when' says when a clause is only relevant in some contracts (e.g. only if personal data is processed).", None),
    ("  The 'Draft note' column was written by AI. Verify any statute or section it cites before relying on it.", None),
    ("", None),
    ("Sheets", BOLD),
    ("  Sign-off          your details and declaration (required)", None),
    ("  Clause decisions  the two questions above, per contract type and jurisdiction", None),
    ("  Clause wording    plain-language description and drafting instruction for each clause", None),
    ("  Boilerplate       standard clauses acceptable in any contract", None),
    ("  Jurisdictions     governing-law wording", None),
    ("", None),
    ("Please return the completed file by email from your own address. Estimated time: 45-60 minutes.", None),
]


def _pairs(data):
    return [(ct, j) for ct in data["requirements"] for j in data["jurisdictions"]]


def _yn(b):
    return "Yes" if b else "No"


def export_validation(out: str | Path, draft: str | Path | None = None) -> Path:
    data = yaml.safe_load(Path(draft or DRAFT_REPO).read_text(encoding="utf-8"))
    cats, req, pairs = data["categories"], data["requirements"], _pairs(data)
    cands = set(data.get("candidates", []))
    wb = Workbook()
    yn = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
    trig_dv = DataValidation(type="list", formula1='"' + ",".join(TRIGGERS) + '"', allow_blank=True)
    keep_dv = DataValidation(type="list", formula1='"Keep,Drop"', allow_blank=True)

    ws = wb.active; ws.title = "Read me"
    for i, (line, f) in enumerate(README, 1):
        c = ws.cell(i, 1, line)
        if f: c.font = f
    ws.column_dimensions["A"].width = 115

    ws = wb.create_sheet("Sign-off")
    ws.cell(1, 1, "Reviewer sign-off (all fields required)").font = BOLD
    for i, f in enumerate(SIGNOFF_FIELDS, 3):
        ws.cell(i, 1, f).font = BOLD
        ws.cell(i, 2).fill = YELLOW
    ws.cell(3 + len(SIGNOFF_FIELDS) + 1, 1, "Declaration").font = BOLD
    d = ws.cell(3 + len(SIGNOFF_FIELDS) + 1, 2, DECLARATION); d.alignment = WRAP
    ws.row_dimensions[3 + len(SIGNOFF_FIELDS) + 1].height = 90
    ws.column_dimensions["A"].width = 38; ws.column_dimensions["B"].width = 70

    # ---- Clause decisions
    ws = wb.create_sheet("Clause decisions")
    for dv in (yn, trig_dv):
        ws.add_data_validation(dv)
    fixed = ["ID", "Clause", "Applies when (draft)", "Applies when (yours)"]
    for i, h in enumerate(fixed, 1):
        ws.cell(2, i, h).font = BOLD
        ws.merge_cells(start_row=1, start_column=i, end_row=1, end_column=i)
    col = len(fixed) + 1
    for ct, j in pairs:
        ws.cell(1, col, f"{ct} / {j}").font = BOLD
        ws.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col + 3)
        ws.cell(1, col).alignment = CENTER
        for k, h in enumerate(["Draft: legally required", "Draft: expected",
                               "YOUR: legally required", "YOUR: expected"]):
            c = ws.cell(2, col + k, h); c.font = BOLD; c.alignment = CENTER
            ws.column_dimensions[get_column_letter(col + k)].width = 11
        ws.cell(2, col).border = THIN
        col += 4
    tail = ["Draft note (AI-generated: verify)", "Points to decide", "Your comments", "Row checked (Yes)"]
    for k, h in enumerate(tail):
        ws.cell(2, col + k, h).font = BOLD
    ws.row_dimensions[2].height = 45
    for r, cid in enumerate(cats, 3):
        cat = cats[cid]
        is_c = cid in cands
        ws.cell(r, 1, cid).alignment = WRAP
        nm = ws.cell(r, 2, cat["name"]); nm.font = BOLD; nm.alignment = WRAP
        trig = cat.get("trigger", "always")
        ws.cell(r, 3, f"{trig}: {TRIGGERS.get(trig, '')}").alignment = WRAP
        t = ws.cell(r, 4); t.fill = YELLOW; trig_dv.add(t)
        c = len(fixed) + 1
        for ct, j in pairs:
            tiers = req[ct][j]
            dl = ws.cell(r, c, "—" if is_c else _yn(cid in tiers.get("legal", [])))
            de = ws.cell(r, c + 1, "—" if is_c else _yn(cid in tiers.get("expected", [])))
            for cell in (dl, de):
                cell.fill = BLUE if is_c else GREY; cell.alignment = CENTER
            for k in (2, 3):
                y = ws.cell(r, c + k); y.fill = YELLOW; y.alignment = CENTER; yn.add(y)
            c += 4
        ws.cell(r, c, cat.get("draft_note", "")).alignment = WRAP
        p = ws.cell(r, c + 1, cat.get("decide", "")); p.alignment = WRAP; p.font = Font(color="C00000")
        ws.cell(r, c + 2).fill = YELLOW; ws.cell(r, c + 2).alignment = WRAP
        chk = ws.cell(r, c + 3); chk.fill = YELLOW; yn.add(chk)
        if is_c:
            ws.cell(r, 2).fill = BLUE
        ws.row_dimensions[r].height = 75
    for k, w in zip(range(c, c + 4), (60, 40, 40, 12)):
        ws.column_dimensions[get_column_letter(k)].width = w
    ws.column_dimensions["A"].width = 16; ws.column_dimensions["B"].width = 26
    ws.column_dimensions["C"].width = 26; ws.column_dimensions["D"].width = 16
    ws.freeze_panes = "E3"

    # ---- Clause wording
    ws = wb.create_sheet("Clause wording"); ws.add_data_validation(yn)
    heads = ["ID", "Clause", "Draft description", "YOUR description (blank = agree)",
             "Draft drafting instruction", "YOUR drafting instruction (blank = agree)", "Row checked (Yes)"]
    for i, h in enumerate(heads, 1):
        ws.cell(1, i, h).font = BOLD
    for r, cid in enumerate(cats, 2):
        cat = cats[cid]
        ws.cell(r, 1, cid).alignment = WRAP; ws.cell(r, 2, cat["name"]).alignment = WRAP
        ws.cell(r, 3, cat["canonical"]).alignment = WRAP
        ws.cell(r, 5, cat["template"]).alignment = WRAP
        for k in (4, 6):
            ws.cell(r, k).fill = YELLOW; ws.cell(r, k).alignment = WRAP
        chk = ws.cell(r, 7); chk.fill = YELLOW; yn.add(chk)
        ws.row_dimensions[r].height = 80
    for k, w in zip("ABCDEFG", (16, 24, 55, 45, 50, 45, 12)):
        ws.column_dimensions[k].width = w
    ws.freeze_panes = "C2"

    # ---- Boilerplate
    ws = wb.create_sheet("Boilerplate"); ws.add_data_validation(yn); ws.add_data_validation(keep_dv)
    for i, h in enumerate(["#", "Draft text", "Draft decision", "YOUR decision (Keep/Drop; blank = agree)",
                           "YOUR revised text (blank = agree)", "Row checked (Yes)"], 1):
        ws.cell(1, i, h).font = BOLD
    rows = ([(t, "Keep") for t in data.get("boilerplate", [])] +
            [(t, "Drop") for t in data.get("boilerplate_dropped", [])] +
            [(t, "— candidate") for t in data.get("boilerplate_candidates", [])])
    for r, (t, dec) in enumerate(rows, 2):
        ws.cell(r, 1, r - 1).alignment = WRAP; ws.cell(r, 2, t).alignment = WRAP
        dc = ws.cell(r, 3, dec); dc.fill = BLUE if dec.startswith("—") else GREY; dc.alignment = WRAP
        y = ws.cell(r, 4); y.fill = YELLOW; keep_dv.add(y)
        ws.cell(r, 5).fill = YELLOW; ws.cell(r, 5).alignment = WRAP
        chk = ws.cell(r, 6); chk.fill = YELLOW; yn.add(chk)
        ws.row_dimensions[r].height = 48
    for k, w in zip("ABCDEF", (5, 75, 14, 18, 60, 12)):
        ws.column_dimensions[k].width = w

    # ---- Jurisdictions
    ws = wb.create_sheet("Jurisdictions")
    for i, h in enumerate(["Code", "Name", "Draft governing-law wording", "YOUR wording (blank = agree)"], 1):
        ws.cell(1, i, h).font = BOLD
    for r, (j, jd) in enumerate(data["jurisdictions"].items(), 2):
        ws.cell(r, 1, j); ws.cell(r, 2, jd.get("name", j)); ws.cell(r, 3, jd.get("governing_law", ""))
        ws.cell(r, 4).fill = YELLOW
    for k, w in zip("ABCD", (8, 34, 40, 40)):
        ws.column_dimensions[k].width = w

    out = Path(out); wb.save(out)
    return out


def _s(v) -> str:
    return "" if v is None else str(v).strip()


def _yes(v) -> bool | None:
    t = _s(v).lower()
    if t in ("yes", "y"): return True
    if t in ("no", "n"): return False
    if t in ("", "—"): return None
    raise ValueError(f"expected Yes or No, got {v!r}")


def import_validation(form: str | Path, draft: str | Path | None = None,
                      out: str | Path | None = None) -> dict:
    data = yaml.safe_load(Path(draft or DRAFT_REPO).read_text(encoding="utf-8"))
    cats, req, pairs = data["categories"], data["requirements"], _pairs(data)
    cands = set(data.get("candidates", []))
    wb = load_workbook(form, data_only=True)
    problems, changes = [], []

    # Sign-off
    ws = wb["Sign-off"]
    sign = {_s(r[0]): _s(r[1]) for r in ws.iter_rows(min_row=3, max_row=2 + len(SIGNOFF_FIELDS), values_only=True)}
    for f in SIGNOFF_FIELDS:
        if not sign.get(f):
            problems.append(f"Sign-off: '{f}' is empty")
    if sign.get("Declaration (type YES)", "").upper() != "YES":
        problems.append("Sign-off: declaration not confirmed (type YES)")

    # Clause decisions
    ws = wb["Clause decisions"]
    head = [_s(c.value) for c in ws[2]]
    chk_col = head.index("Row checked (Yes)")
    com_col = head.index("Your comments")
    new_req = {ct: {j: {"expected": [], "legal": []} for j in data["jurisdictions"]} for ct in data["requirements"]}
    comments = {}
    for row in ws.iter_rows(min_row=3, values_only=True):
        cid = _s(row[0])
        if cid not in cats:
            continue
        name = cats[cid]["name"]
        try:
            if _yes(row[chk_col]) is not True:
                problems.append(f"Clause decisions: '{name}' not marked as checked")
        except ValueError as e:
            problems.append(f"Clause decisions: '{name}' Row checked: {e}")
        trig = _s(row[3])
        if trig:
            if trig not in TRIGGERS:
                problems.append(f"Clause decisions: '{name}' unknown 'Applies when' value {trig!r}")
            elif trig != cats[cid].get("trigger", "always"):
                changes.append(f"{name}: applies when -> {trig}")
                cats[cid]["trigger"] = trig
        if _s(row[com_col]):
            comments[cid] = _s(row[com_col])
        c = 4
        for ct, j in pairs:
            for k, tier in ((2, "legal"), (3, "expected")):
                try:
                    yours = _yes(row[c + k])
                except ValueError as e:
                    problems.append(f"Clause decisions: '{name}' {ct}/{j} {tier}: {e}"); continue
                draft_v = None if cid in cands else (cid in req[ct][j].get(tier, []))
                if yours is None and draft_v is None:
                    problems.append(f"Clause decisions: candidate '{name}' needs an answer for {ct}/{j} {tier}")
                    continue
                val = draft_v if yours is None else yours
                if yours is not None and yours != draft_v:
                    changes.append(f"{name} - {ct}/{j} {tier}: {_yn(draft_v) if draft_v is not None else 'undecided'} -> {_yn(yours)}")
                if val:
                    new_req[ct][j][tier].append(cid)
            c += 4

    # Clause wording
    ws = wb["Clause wording"]
    for row in ws.iter_rows(min_row=2, values_only=True):
        cid = _s(row[0])
        if cid not in cats:
            continue
        if _s(row[6]).lower() not in ("yes", "y"):
            problems.append(f"Clause wording: '{cats[cid]['name']}' not marked as checked")
        if _s(row[3]) and _s(row[3]) != cats[cid]["canonical"]:
            cats[cid]["canonical"] = _s(row[3]); changes.append(f"{cats[cid]['name']}: description revised")
        if _s(row[5]) and _s(row[5]) != cats[cid]["template"]:
            cats[cid]["template"] = _s(row[5]); changes.append(f"{cats[cid]['name']}: drafting instruction revised")

    # Boilerplate
    ws = wb["Boilerplate"]
    bp = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        text = _s(row[1])
        if not text:
            continue
        if _s(row[5]).lower() not in ("yes", "y"):
            problems.append(f"Boilerplate #{row[0]}: not marked as checked")
        draft_dec, yours = _s(row[2]), _s(row[3]).capitalize()
        if yours and yours not in ("Keep", "Drop"):
            problems.append(f"Boilerplate #{row[0]}: decision must be Keep or Drop"); continue
        if not yours and draft_dec.startswith("—"):
            problems.append(f"Boilerplate #{row[0]}: candidate needs Keep or Drop"); continue
        dec = yours or draft_dec
        if yours and yours != draft_dec:
            changes.append(f"Boilerplate #{row[0]}: {draft_dec} -> {yours}")
        if dec == "Keep":
            rev = _s(row[4])
            if rev and rev != text:
                changes.append(f"Boilerplate #{row[0]}: wording revised")
            bp.append(rev or text)

    # Jurisdictions
    ws = wb["Jurisdictions"]
    for row in ws.iter_rows(min_row=2, values_only=True):
        j, rev = _s(row[0]), _s(row[3])
        if j in data["jurisdictions"] and rev and rev != data["jurisdictions"][j].get("governing_law"):
            data["jurisdictions"][j]["governing_law"] = rev
            changes.append(f"{j}: governing-law wording revised")

    if problems:
        raise ValueError("The form is incomplete; nothing was written:\n  - " + "\n  - ".join(problems))

    used = {c for ct in new_req.values() for t in ct.values() for v in t.values() for c in v}
    for cid in list(cats):
        cats[cid].pop("candidate", None)
        cats[cid].pop("decide", None)
        if cid in comments:
            cats[cid]["reviewer_comment"] = comments[cid]
    form_hash = hashlib.sha256(Path(form).read_bytes()).hexdigest()
    result = {
        "version": 2,
        "status": "VALIDATED",
        "review": {"reviewer": {k: v for k, v in sign.items() if not k.startswith("Declaration")},
                   "declaration": DECLARATION,
                   "draft_preparation": "AI-assisted draft, reviewed and approved by the reviewer named above",
                   "form_file": Path(form).name, "form_sha256": form_hash,
                   "n_changes_from_draft": len(changes)},
        "categories": {k: v for k, v in cats.items() if k in used or k in data["categories"]},
        "requirements": new_req,
        "jurisdictions": data["jurisdictions"],
        "boilerplate": bp,
    }
    dst = Path(out) if out else DEFAULT_REPO
    if dst.exists():
        shutil.copy(dst, dst.with_suffix(".yaml.bak"))
    dst.write_text("# Lawyer-validated clause repository (two tiers). Written by `thv import-validation`.\n"
                   + yaml.safe_dump(result, sort_keys=False, allow_unicode=True, width=100),
                   encoding="utf-8")
    return {"written": str(dst), "reviewer": sign, "changes": changes}
