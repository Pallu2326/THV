from thv.config import THVConfig
from thv.evaluate import evaluate
from thv.review import ReviewInput
from thv.review_app import create_app


def _gt(draft):
    return {c: True for c in draft["verification"]["clause_ids"]}


def _ratings(draft, score=4):
    return {c: [score] * 4 for c in draft["verification"]["verified"]}


def test_hitl_loop_and_tables(runner, tmp_path):
    st = runner.store
    # THV, case c1: first draft lacks Force Majeure -> Reject -> regenerated -> Approve
    d0 = runner.generate("c1", "THV")
    dr0 = st.draft(d0)
    assert "force_majeure" in dr0["verification"]["missing"]
    nxt = runner.submit_review(d0, ReviewInput("lawyer1", "Reject", comments="Add force majeure",
                                               gt_presence={**_gt(dr0), "force_majeure": False}))
    assert nxt is not None
    dr1 = st.draft(nxt)
    assert dr1["iteration"] == 1 and "Force Majeure" in dr1["prompt"].split("REVISION FEEDBACK")[1]
    assert runner.submit_review(nxt, ReviewInput("lawyer1", "Approve", ratings=_ratings(dr1),
                                                 gt_presence=_gt(dr1), quality_q=90)) is None
    # THV, case c2: approved with modifications -> loop stops, edits counted
    d = runner.generate("c2", "THV"); dr = st.draft(d)
    edited = dr["output"].replace("arbitration seated in Bengaluru",
                                  "the courts of Bengaluru, after thirty days of negotiation")
    assert runner.submit_review(d, ReviewInput("lawyer2", "ApproveWithMod", final_text=edited,
                                               ratings=_ratings(dr, 3), gt_presence=_gt(dr))) is None
    # Baseline: single pass even on Reject
    for c in ("c1", "c2"):
        b = runner.generate(c, "GPT-4 Direct"); bd = st.draft(b)
        assert runner.submit_review(b, ReviewInput("lawyer1", "Reject", ratings=_ratings(bd, 2),
                                                   gt_presence=_gt(bd))) is None
    # Second review for reliability does not affect the loop
    runner.submit_review(d, ReviewInput("lawyer3", "ApproveWithMod", final_text=edited,
                                        ratings=_ratings(dr, 3), is_primary=False))

    res = evaluate(st, runner.cfg, tmp_path / "out", reference="THV")
    t3 = {r["Method"]: r for r in res["tables"]["Table 3 - Overall performance (mean, 95% bootstrap CI)"]}
    t4 = res["tables"]["Table 4 - Clause-level completeness (%)"]
    pooled = next(r for r in t4 if r["Clause"].startswith("Per-contract mean"))
    for m in ("THV", "GPT-4 Direct"):
        assert abs(t3[m]["ccs"] - pooled[m]) < 1e-9          # Table 3 CCS == Table 4 per-contract row
    # EAR counts first-pass Approve only: c1 was rejected first, c2 approved with mods
    assert t3["THV"]["ear"] == 0.0 and t3["GPT-4 Direct"]["ear"] == 0.0
    t6 = {r["Method"]: r for r in res["tables"]["Table 6 - Expert decisions and HITL iterations"]}
    assert t6["THV"]["Final Approve"] == 1 and t6["THV"]["Final ApproveWithMod"] == 1
    assert t3["THV"]["hre"] > 0
    cm = {r["Method"]: r for r in res["tables"]["Table 10 - Clause verifier vs expert labels"]}
    thv = cm["THV"]
    assert thv["Decisions"] == thv["TP (pred present, present)"] + thv["FP (pred present, absent)"] \
        + thv["FN (pred missing, present)"] + thv["TN (pred missing, absent)"]
    assert res["reliability"]["n_double_reviewed"] == 1
    assert (tmp_path / "out" / "report.md").exists()


def test_review_app(runner):
    did = runner.generate("c1", "THV")
    client = create_app(runner).test_client()
    assert client.get("/").status_code == 200
    page = client.get(f"/draft/{did}").get_data(as_text=True)
    assert "MISSING" in page and "Actually present?" in page
    d = runner.store.draft(did)
    form = {"reviewer": "lawyer1", "decision": "Approve", "t0": "0", "second": "0",
            "final_text": d["output"], "comments": ""}
    for c in d["verification"]["clause_ids"]:
        form[f"gt_{c}"] = "1"
        for k in range(4):
            form[f"r_{c}_{k}"] = "4"
    for f in d["hallucination"]["flagged"]:
        form[f"disp_{f['index']}"] = "acc"
    assert client.post(f"/draft/{did}", data=form).status_code == 302
    assert runner.store.draft(did)["status"] == "reviewed"
    rv = runner.store.reviews(did)[0]
    assert rv["decision"] == "Approve" and len(rv["ratings"]) == len(d["verification"]["clause_ids"])
