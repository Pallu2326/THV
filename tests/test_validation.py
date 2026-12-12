import pytest
from openpyxl import load_workbook

from conftest import FULL, REQ
from thv import ClauseRepository
from thv.validation import SIGNOFF_FIELDS, export_validation, import_validation
from thv.verify import verify_clauses


def _fill(form, path, *, sign=True, check=True, candidates=True, change=None):
    wb = load_workbook(form)
    if sign:
        ws = wb["Sign-off"]
        vals = ["Adv. Test", "KAR/123/2000", "Karnataka", "28", "India", "2026-11-03", "YES", "Adv. Test"]
        for i, v in enumerate(vals, 3):
            ws.cell(i, 2, v)
    ws = wb["Clause decisions"]
    head = [c.value for c in ws[2]]
    chk = head.index("Row checked (Yes)") + 1
    for r in range(3, ws.max_row + 1):
        if check:
            ws.cell(r, chk, "Yes")
        if candidates and ws.cell(r, 5).value == "—":
            for c in range(5, chk - 4, 4):
                ws.cell(r, c + 2, "No"); ws.cell(r, c + 3, "No")
        if change and ws.cell(r, 1).value == change[0]:
            col = head.index("YOUR: expected", 4 + 4 * change[1]) + 1
            ws.cell(r, col, change[2])
    for name, col in (("Clause wording", 7), ("Boilerplate", 6)):
        s = wb[name]
        for r in range(2, s.max_row + 1):
            if check and s.cell(r, 2).value:
                s.cell(r, col, "Yes")
            if name == "Boilerplate" and candidates and str(s.cell(r, 3).value).startswith("—"):
                s.cell(r, 4, "Drop")
    wb.save(path)
    return path


def test_incomplete_form_is_rejected(tmp_path):
    form = export_validation(tmp_path / "form.xlsx")
    with pytest.raises(ValueError) as e:
        import_validation(form, out=tmp_path / "repo.yaml")
    msg = str(e.value)
    assert "Sign-off" in msg and "not marked as checked" in msg and "candidate" in msg
    assert not (tmp_path / "repo.yaml").exists()
    for flag in ("sign", "check", "candidates"):
        f = _fill(form, tmp_path / f"no_{flag}.xlsx", **{flag: False})
        with pytest.raises(ValueError):
            import_validation(f, out=tmp_path / "repo.yaml")


def test_signed_form_produces_two_tier_repository(tmp_path):
    form = export_validation(tmp_path / "form.xlsx")
    # lawyer: dispute resolution NOT expected in NDA / IN (pair index 0)
    filled = _fill(form, tmp_path / "signed.xlsx", change=("dispute_resolution", 0, "No"))
    res = import_validation(filled, out=tmp_path / "repo.yaml")
    assert any("Dispute Resolution - NDA/IN expected: Yes -> No" in c for c in res["changes"])
    repo = ClauseRepository.load(tmp_path / "repo.yaml")
    assert repo.v2 and repo.data["status"] == "VALIDATED"
    assert repo.data["review"]["reviewer"]["Full name"] == "Adv. Test"
    exp, leg = repo.tiers("NDA", "IN")
    assert "dispute_resolution" not in exp and "dispute_resolution" in repo.tiers("NDA", "UK")[0]
    assert set(leg) == {"parties", "confidentiality"}

    # Conditional clauses follow the case triggers
    no_pd = [m.id for m in repo.mandatory("Service Agreement", "IN", {"personal_data": False})]
    pd = [m.id for m in repo.mandatory("Service Agreement", "IN", {"personal_data": True})]
    assert "data_protection" in pd and "data_protection" not in no_pd

    # CCS is computed on the expected tier, LRC on the legal tier
    m = repo.mandatory("NDA", "IN", {})
    tiers = {x.id: x.tier for x in m}
    assert tiers["parties"] == "both" and tiers["liability"] == "expected"
    from thv.models import HashingEncoder
    rep = verify_clauses(FULL, m, HashingEncoder(), tau=0.35)
    assert rep.lrc is not None and set(rep.legal_ids) == {"parties", "confidentiality"}
    assert set(rep.scored_ids) == {x.id for x in m if x.tier in ("expected", "both")}
