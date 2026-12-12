"""Lawyer review of the clause repository via an Excel form.

  thv export-clause-review --out Clause_Review_Form.xlsx
      -> send to the lawyer; they fill in the yellow columns
  thv import-clause-review --form Clause_Review_Form_filled.xlsx
      -> writes thv/data/clause_repository.yaml (old file kept as .bak)

Blank yellow cells mean "keep the current value"."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .clauses import STARTER_REPO as DEFAULT_REPO

YELLOW = PatternFill("solid", fgColor="FFF2CC")
GREY = PatternFill("solid", fgColor="E7E6E6")
BOLD = Font(bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")
N_BLANK = 8          # empty rows for the lawyer to add clauses / boilerplate

INSTRUCTIONS = [
    "CLAUSE REVIEW FORM — THV research study",
    "",
    "Purpose: an AI system drafts contracts. For each contract, it checks automatically that the mandatory clauses",
    "listed in this form are present. Please confirm that this list is legally correct.",
    "Fill in only the YELLOW cells. Leave a yellow cell blank to keep the current value.",
    "",
    "Sheet 'Reviewer':",
    "  Your name, qualification and experience (reported in the research paper).",
    "",
    "Sheet 'Mandatory clauses':",
    "  One row per clause; one column per contract type and jurisdiction.",
    "  Grey columns show the current setting. In the yellow column next to each, write Yes or No:",
    "  must every contract of that type, governed by that jurisdiction's law, contain this clause?",
    "  To add a clause, fill one of the empty rows at the bottom of 'Clause definitions' and set Yes/No here.",
    "",
    "Sheet 'Clause definitions':",
    "  Description: a plain sentence saying what the clause does. The system compares contract text against",
    "  it, so it should read like the clause would typically read. Improve it if it is wrong or incomplete.",
    "  Drafting instruction: the short instruction given to the AI when drafting.",
    "",
    "Sheet 'Jurisdictions':",
    "  How the governing-law clause should name each jurisdiction's law.",
    "",
    "Sheet 'Boilerplate':",
    "  Standard clauses (severability, entire agreement, ...) that are acceptable in any contract even though",
    "  the client's requirements do not mention them. The system will not flag these as invented content.",
    "  Mark Keep = Yes/No, correct the text if needed, and add others in the empty rows.",
    "",
    "Use 'Comments' anywhere to explain a change. Time needed: about 1-2 hours. Thank you.",
]


def _col(ct: str, j: str) -> str:
    return f"{ct} / {j}"


def _mandatory_matrix(data: dict) -> dict[tuple[str, str], set[str]]:
    out = {}
    for ct, base in data["contract_types"].items():
        for j, jd in data["jurisdictions"].items():
            out[(ct, j)] = set(base) | set((jd.get("add") or {}).get(ct, []))
    return out


def export_review(out: str | Path, repo_path: str | Path | None = None,
                  jurisdictions: list[str] | None = None) -> Path:
    data = yaml.safe_load(Path(repo_path or DEFAULT_REPO).read_text(encoding="utf-8"))
    cats, cts = data["categories"], list(data["contract_types"])
    jurs = jurisdictions or list(data["jurisdictions"])
    matrix = _mandatory_matrix(data)
    wb = Workbook()

    ws = wb.active; ws.title = "Instructions"
    for i, line in enumerate(INSTRUCTIONS, 1):
        ws.cell(i, 1, line).font = BOLD if i == 1 else Font()
    ws.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Reviewer")
    for i, f in enumerate(["Name", "Qualification / bar enrolment", "Years of contract-drafting experience",
                           "Jurisdictions of practice", "Date of review"], 1):
        ws.cell(i, 1, f).font = BOLD
        ws.cell(i, 2).fill = YELLOW
    ws.column_dimensions["A"].width = 40; ws.column_dimensions["B"].width = 50

    yn = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
    ws = wb.create_sheet("Mandatory clauses"); ws.add_data_validation(yn)
    ws.cell(1, 1, "Clause ID").font = BOLD; ws.cell(1, 2, "Clause").font = BOLD
    c = 3
    for ct in cts:
        for j in jurs:
            ws.cell(1, c, f"{_col(ct, j)} (current)").font = BOLD
            ws.cell(1, c + 1, f"{_col(ct, j)} (your answer)").font = BOLD
            ws.column_dimensions[ws.cell(1, c).column_letter].width = 14
            ws.column_dimensions[ws.cell(1, c + 1).column_letter].width = 14
            c += 2
    ws.cell(1, c, "Comments").font = BOLD
    ids = list(cats) + [f"new_{k}" for k in range(1, N_BLANK + 1)]
    for r, cid in enumerate(ids, 2):
        new = cid.startswith("new_")
        ws.cell(r, 1, cid); ws.cell(r, 2, "" if new else cats[cid]["name"])
        if new:
            ws.cell(r, 2, f"=IF('Clause definitions'!B{r}=\"\",\"\",'Clause definitions'!B{r})")
        col = 3
        for ct in cts:
            for j in jurs:
                cur = ws.cell(r, col, "" if new else ("Yes" if cid in matrix[(ct, j)] else "No"))
                cur.fill = GREY
                ans = ws.cell(r, col + 1); ans.fill = YELLOW; yn.add(ans)
                col += 2
        ws.cell(r, col).fill = YELLOW
    ws.column_dimensions["A"].width = 18; ws.column_dimensions["B"].width = 30
    ws.freeze_panes = "C2"

    ws = wb.create_sheet("Clause definitions")
    heads = ["Clause ID", "Clause name", "Current description", "Revised description",
             "Current drafting instruction", "Revised drafting instruction", "Comments"]
    for i, h in enumerate(heads, 1):
        ws.cell(1, i, h).font = BOLD
    for r, cid in enumerate(ids, 2):
        new = cid.startswith("new_")
        ws.cell(r, 1, cid)
        ws.cell(r, 2, "" if new else cats[cid]["name"])
        if new:
            ws.cell(r, 2).fill = YELLOW
        ws.cell(r, 3, "" if new else cats[cid]["canonical"]).alignment = WRAP
        ws.cell(r, 5, "" if new else cats[cid]["template"]).alignment = WRAP
        for k in (4, 6, 7):
            ws.cell(r, k).fill = YELLOW; ws.cell(r, k).alignment = WRAP
    for k, w in zip("ABCDEFG", (16, 26, 55, 55, 45, 45, 30)):
        ws.column_dimensions[k].width = w
    ws.freeze_panes = "C2"

    ws = wb.create_sheet("Jurisdictions")
    for i, h in enumerate(["Code", "Name", "Current governing-law wording", "Revised wording", "Comments"], 1):
        ws.cell(1, i, h).font = BOLD
    for r, j in enumerate(jurs, 2):
        jd = data["jurisdictions"][j]
        ws.cell(r, 1, j); ws.cell(r, 2, jd.get("name", j)); ws.cell(r, 3, jd.get("governing_law", ""))
        ws.cell(r, 4).fill = YELLOW; ws.cell(r, 5).fill = YELLOW
    for k, w in zip("ABCDE", (8, 32, 40, 40, 30)):
        ws.column_dimensions[k].width = w

    ws = wb.create_sheet("Boilerplate"); ws.add_data_validation(yn)
    for i, h in enumerate(["#", "Current text", "Keep? (Yes/No)", "Revised or new text", "Comments"], 1):
        ws.cell(1, i, h).font = BOLD
    bp = data.get("boilerplate", [])
    for r in range(2, 2 + len(bp) + N_BLANK):
        k = r - 2
        ws.cell(r, 1, k + 1)
        ws.cell(r, 2, bp[k] if k < len(bp) else "").alignment = WRAP
        keep = ws.cell(r, 3); keep.fill = YELLOW; yn.add(keep)
        for col in (4, 5):
            ws.cell(r, col).fill = YELLOW; ws.cell(r, col).alignment = WRAP
    for k, w in zip("ABCDE", (5, 70, 14, 70, 30)):
        ws.column_dimensions[k].width = w

    out = Path(out)
    wb.save(out)
    return out


def _s(v) -> str:
    return "" if v is None else str(v).strip()


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "clause"


def import_review(form: str | Path, repo_path: str | Path | None = None,
                  out: str | Path | None = None) -> dict:
    """Apply the filled form to the YAML. Returns a summary of changes."""
    src = Path(repo_path or DEFAULT_REPO)
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    wb = load_workbook(form, data_only=True)
    changes: list[str] = []
    cats = data["categories"]

    # Both sheets list clauses in the same row order, so rows are matched by position;
    # the ID the form was generated with is taken from 'Mandatory clauses' column A, in
    # case the reviewer renamed IDs in one sheet only.
    form_ids = {r: _s(v) for r, (v,) in enumerate(
        wb["Mandatory clauses"].iter_rows(min_row=2, max_col=1, values_only=True), 2)}

    # Clause definitions (incl. new clauses)
    ws = wb["Clause definitions"]
    id_map = {}
    for r, row in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
        cid, name, _, desc, _, instr = (list(row) + [None] * 7)[:6]
        cid, name, desc, instr = _s(cid), _s(name), _s(desc), _s(instr)
        orig = form_ids.get(r, cid)
        if orig.startswith("new_") or (cid and cid not in cats and not orig in cats):
            if not name:
                continue
            if not desc or not instr:
                raise ValueError(f"New clause '{name}' needs both a description and a drafting instruction")
            nid = _slug(cid) if cid and not cid.startswith("new_") else _slug(name)
            while nid in cats:
                nid += "_x"
            cats[nid] = {"name": name, "canonical": desc, "template": instr}
            id_map[orig] = nid
            changes.append(f"added clause '{name}' ({nid})")
            continue
        cid = orig
        if cid not in cats:
            continue
        id_map[cid] = cid
        if desc and desc != cats[cid]["canonical"]:
            cats[cid]["canonical"] = desc; changes.append(f"{cid}: description revised")
        if instr and instr != cats[cid]["template"]:
            cats[cid]["template"] = instr; changes.append(f"{cid}: drafting instruction revised")

    # Mandatory matrix
    ws = wb["Mandatory clauses"]
    header = [_s(h) for h in next(ws.iter_rows(min_row=1, max_row=1, values_only=True))]
    cols = {}
    for i, h in enumerate(header):
        m = re.match(r"(.+) / (\w+) \(your answer\)$", h)
        if m:
            cols[i] = (m.group(1), m.group(2))
    cur = _mandatory_matrix(data)
    new = {k: set(v) for k, v in cur.items()}
    for row in ws.iter_rows(min_row=2, values_only=True):
        cid = id_map.get(_s(row[0]))
        if not cid:
            continue
        for i, (ct, j) in cols.items():
            ans = _s(row[i]).lower()
            if ans in ("yes", "y"):
                new[(ct, j)].add(cid)
            elif ans in ("no", "n"):
                new[(ct, j)].discard(cid)
            elif ans:
                raise ValueError(f"'{row[i]}' for {cid} / {ct} / {j}: answer Yes or No")
    for key in cur:
        if new[key] != cur[key]:
            for cid in sorted(new[key] - cur[key]):
                changes.append(f"{key[0]} / {key[1]}: '{cats[cid]['name']}' now mandatory")
            for cid in sorted(cur[key] - new[key]):
                changes.append(f"{key[0]} / {key[1]}: '{cats[cid]['name']}' no longer mandatory")
    # Rebuild base + overlays: base = mandatory in every jurisdiction listed in the YAML
    order = list(cats)
    for ct in data["contract_types"]:
        sets = [new[(ct, j)] for j in data["jurisdictions"]]
        base = set.intersection(*sets)
        data["contract_types"][ct] = [c for c in order if c in base]
        for j, jd in data["jurisdictions"].items():
            extra = [c for c in order if c in new[(ct, j)] - base]
            add = jd.setdefault("add", {}) or {}
            jd["add"] = add
            if extra:
                add[ct] = extra
            else:
                add.pop(ct, None)

    # Jurisdictions
    ws = wb["Jurisdictions"]
    for row in ws.iter_rows(min_row=2, values_only=True):
        j, rev = _s(row[0]), _s(row[3] if len(row) > 3 else None)
        if j in data["jurisdictions"] and rev and rev != data["jurisdictions"][j].get("governing_law"):
            data["jurisdictions"][j]["governing_law"] = rev
            changes.append(f"{j}: governing-law wording revised")

    # Boilerplate
    ws = wb["Boilerplate"]
    bp = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        cur_t, keep, rev = _s(row[1]), _s(row[2]).lower(), _s(row[3])
        if not cur_t and not rev:
            continue
        if keep in ("no", "n"):
            changes.append(f"boilerplate removed: {cur_t[:60]}"); continue
        text = rev or cur_t
        if rev and cur_t and rev != cur_t:
            changes.append(f"boilerplate revised: {cur_t[:60]}")
        if rev and not cur_t:
            changes.append(f"boilerplate added: {rev[:60]}")
        bp.append(text)
    data["boilerplate"] = bp

    # Reviewer record
    ws = wb["Reviewer"]
    reviewer = {_s(r[0]): _s(r[1]) for r in ws.iter_rows(min_row=1, values_only=True) if _s(r[0])}
    data["review"] = reviewer

    dst = Path(out) if out else src
    if dst.exists():
        shutil.copy(dst, dst.with_suffix(".yaml.bak"))
    header_comment = ("# Mandatory clause repository M_{C,J}. Updated from the lawyer's clause review form.\n"
                      "# Previous version saved alongside as .yaml.bak\n\n")
    dst.write_text(header_comment + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100),
                   encoding="utf-8")
    return {"written": str(dst), "reviewer": reviewer, "changes": changes}
