import numpy as np

from conftest import FULL, NO_FM, REQ
from thv.hallucination import assess_hallucinations
from thv.prompt import build_structured_prompt
from thv.review import count_edits
from thv.segment import atomic_statements, sections
from thv.stats import cohen_kappa, gwet_ac1, icc_2_1, paired_bootstrap
from thv.trust import calibrate_weights, perturbations, trust_level, trust_score
from thv.verify import verify_clauses


def test_repository_overlay(repo):
    base = [m.id for m in repo.mandatory("Employment Contract", "US")]
    uk = [m.id for m in repo.mandatory("Employment Contract", "UK")]
    assert len(base) == 10 and set(base) < set(uk)
    assert {"notice_period", "data_protection", "written_terms"} <= set(uk)
    gl = next(m for m in repo.mandatory("NDA", "IN") if m.id == "governing_law")
    assert "laws of India" in gl.canonical


def test_structured_prompt_blocks(repo):
    p = build_structured_prompt(REQ, "NDA", "IN", repo)
    for block in ("ROLE", "REQUIREMENTS", "MANDATORY CLAUSES", "FORMAT"):
        assert block in p
    for m in repo.mandatory("NDA", "IN"):
        assert m.name in p
    assert "Acme Software" in p


def test_sections_and_atoms():
    segs = sections(FULL)
    heads = [s.heading for s in segs]
    assert "1. Parties" in heads and "10. Force Majeure" in heads
    atoms = atomic_statements("The fee is due monthly; late payment accrues interest. (a) First item here now (b) second item here too.")
    assert len(atoms) >= 3


def test_verifier_flags_missing_force_majeure(repo, enc, cfg):
    m = repo.mandatory("NDA", "IN")
    full = verify_clauses(FULL, m, enc, cfg.tau)
    part = verify_clauses(NO_FM, m, enc, cfg.tau)
    assert "force_majeure" in full.verified
    assert "force_majeure" in part.missing
    assert part.ccs < full.ccs
    assert 0 <= part.cci <= 1
    again = verify_clauses(NO_FM, m, enc, cfg.tau)
    assert again.to_dict() == part.to_dict()          # deterministic


def test_hallucination_flags_invented_amount_not_boilerplate(repo, enc, nli, cfg):
    text = FULL + "\n12. Penalty\nA breaching party shall pay a penalty of INR 50,000 within seven days.\n"
    rep = assess_hallucinations(text, REQ, repo.boilerplate, enc, nli, cfg.delta, cfg.alpha,
                                cfg.template_tau, cfg.nli_top_k)
    flagged = " ".join(f.statement for f in rep.flagged)
    assert "50,000" in flagged
    assert "remaining provisions shall continue" not in flagged
    assert rep.n_template >= 1
    assert 0 < rep.hr < 100


def test_count_edits():
    a = "The fee is due monthly. Interest accrues on late payment. Either party may terminate."
    assert count_edits(a, a) == 0
    assert count_edits(a, a.replace("monthly", "monthy")) == 0                 # typo-level
    assert count_edits(a, a.replace("Interest accrues on late payment.",
                                    "No interest is charged on any overdue amounts.")) == 1
    assert count_edits(a, a + " This agreement is governed by Indian law.") == 1


def test_agreement_statistics():
    a = ["A", "A", "M", "R", "A", "A"]
    b = ["A", "A", "M", "A", "A", "A"]
    k = cohen_kappa(a, b)
    assert 0 < k < 1 and gwet_ac1(a, b) > k
    M = np.array([[0.9, 0.85], [0.6, 0.65], [0.3, 0.35], [0.8, 0.8]])
    assert icc_2_1(M) > 0.9
    t = paired_bootstrap([1, 2, 3, 4, 5] * 4, [0, 1, 2, 3, 4] * 4, n_boot=2000)
    assert abs(t["diff"] - 1) < 1e-9 and t["p"] < 0.01


def test_trust_score_and_calibration():
    assert abs(trust_score(99.16, 91.33, 0.989) - 96.36) < 0.02
    assert trust_level(96.4) == "High" and trust_level(85) == "Medium" and trust_level(70) == "Low"
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(70, 100, 300), rng.uniform(40, 100, 300), rng.uniform(60, 100, 300)])
    w_true = np.array([0.5, 0.3, 0.2])
    q = X @ w_true + rng.normal(0, 1, 300)
    w, rho = calibrate_weights(X, q, step=0.05)
    assert rho > 0.95 and np.abs(w - w_true).max() <= 0.1
    assert all(abs(v.sum() - 1) < 1e-9 for v in perturbations((0.45, 0.35, 0.20)))
