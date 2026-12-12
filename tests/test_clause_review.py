from openpyxl import load_workbook

from thv.clause_review import export_review, import_review
from thv.clauses import STARTER_REPO as DEFAULT_REPO, ClauseRepository


def test_clause_review_roundtrip(tmp_path):
    repo = tmp_path / "repo.yaml"
    repo.write_text(DEFAULT_REPO.read_text(encoding="utf-8"), encoding="utf-8")
    form = export_review(tmp_path / "form.xlsx", repo, ["IN", "UK"])

    # Unfilled form changes nothing
    res = import_review(form, repo, tmp_path / "same.yaml")
    assert res["changes"] == []
    a, b = ClauseRepository.load(repo), ClauseRepository.load(tmp_path / "same.yaml")
    for ct in a.contract_types:
        for j in a.jurisdictions:
            assert {m.id for m in a.mandatory(ct, j)} == {m.id for m in b.mandatory(ct, j)}

    # Lawyer: payment not mandatory for NDAs (IN, UK); add a non-solicitation clause for
    # Employment/IN; revise the force majeure description; drop one boilerplate.
    wb = load_workbook(form)
    ws = wb["Mandatory clauses"]
    head = [c.value for c in ws[1]]
    col = {h: i + 1 for i, h in enumerate(head)}
    rows = {ws.cell(r, 1).value: r for r in range(2, ws.max_row + 1)}
    ws.cell(rows["payment"], col["NDA / IN (your answer)"], "No")
    ws.cell(rows["payment"], col["NDA / UK (your answer)"], "No")
    ws.cell(rows["new_1"], col["Employment Contract / IN (your answer)"], "Yes")
    d = wb["Clause definitions"]
    drow = {d.cell(r, 1).value: r for r in range(2, d.max_row + 1)}
    d.cell(drow["new_1"], 1, "non_solicitation")      # reviewer renamed the ID here only
    d.cell(drow["new_1"], 2, "Non-Solicitation")
    d.cell(drow["new_1"], 4, "The employee shall not solicit clients or employees of the employer for a stated period after leaving.")
    d.cell(drow["new_1"], 6, "Restrict solicitation of clients and staff for a reasonable period, consistent with Indian law.")
    d.cell(drow["force_majeure"], 4, "Neither party is liable for failure caused by force majeure events beyond its control, with notice required.")
    wb["Boilerplate"].cell(3, 3, "No")
    wb["Reviewer"].cell(1, 2, "Adv. Test Reviewer")
    wb.save(tmp_path / "filled.xlsx")

    res = import_review(tmp_path / "filled.xlsx", repo, tmp_path / "new.yaml")
    r = ClauseRepository.load(tmp_path / "new.yaml")
    assert "payment" not in [m.id for m in r.mandatory("NDA", "IN")]
    assert "payment" not in [m.id for m in r.mandatory("NDA", "UK")]
    assert "payment" in [m.id for m in r.mandatory("NDA", "US")]        # untouched jurisdiction
    assert "non_solicitation" in [m.id for m in r.mandatory("Employment Contract", "IN")]
    assert "non_solicitation" not in [m.id for m in r.mandatory("Employment Contract", "UK")]
    fm = next(m for m in r.mandatory("NDA", "IN") if m.id == "force_majeure")
    assert fm.canonical.startswith("Neither party is liable for failure caused by force majeure")
    assert len(r.boilerplate) == len(a.boilerplate) - 1
    assert r.data["review"]["Name"] == "Adv. Test Reviewer"
    assert len(res["changes"]) >= 5
