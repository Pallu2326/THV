"""Compute every results table of the paper from the audit store.

All numbers come from logged drafts and expert reviews, so the tables are
consistent with one another by construction (CCS in Table 3 equals the pooled
coverage in Table 4, the confusion matrix counts the same clause decisions, etc.).

Measurement conventions (matching the captions of Tables 8-9):
  CCS, CCI, HR   first draft of each case (iteration 0, pre-HITL); CCS/CCI over the
                 'expected' tier of the lawyer-validated repository
  LRC            Legal Requirement Coverage over the 'legal' tier (v2 repository only)
  EAR            first-pass decision == Approve
  LVS            expert ratings on the final draft, over the clauses it verified
  HRE            substantive edits at the iteration that converged (Eq. 22)
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import THVConfig
from .review import APPROVE, APPROVE_WITH_MOD, REJECT, clause_validity
from .stats import (bonferroni, bootstrap_ci, cohen_kappa, gwet_ac1, icc_2_1,
                    paired_bootstrap)
from .store import Store
from .trust import cv_calibrate, sensitivity, trust_level, trust_score

METRICS = ["ccs", "cci", "lrc", "hr", "lvs", "ear", "hre", "ts"]


def _lvs(review: dict | None, verified: list[str]) -> float | None:
    if not review:
        return None
    vals = [clause_validity(r) for cid, r in (review.get("ratings") or {}).items()
            if cid in verified]
    return float(np.mean(vals)) if vals else None


def case_records(store: Store, cfg: THVConfig, require_review: bool = True) -> list[dict]:
    """One record per (method, case) whose final draft has a primary review.
    With require_review=False (automatic-only study), unreviewed cases are included
    using their first draft; expert-based fields (EAR, LVS, HRE, TS, HAR) stay empty."""
    by = defaultdict(list)
    for d in store.drafts():
        by[(d["method"], d["case_id"])].append(d)
    recs = []
    for (method, cid), ds in sorted(by.items()):
        ds.sort(key=lambda d: d["iteration"])
        first, last = ds[0], ds[-1]
        r_first = next(iter(store.reviews(first["draft_id"])), None)
        r_last = next(iter(store.reviews(last["draft_id"])), None)
        if r_first is None or r_last is None:
            if require_review:
                continue                               # incomplete: not counted
            r_first = r_last = None
            last = first
        case = store.case(cid)
        v0, h0 = first["verification"], first["hallucination"]
        rv0, rvL = r_first or {}, r_last or {}
        disp = rv0.get("dispositions") or {}
        flags = h0.get("flagged", [])
        n_acc = sum(disp.get(str(f["index"])) == "acc" for f in flags)
        n_rej = sum(disp.get(str(f["index"])) == "rej" for f in flags)
        lvs = _lvs(r_last, last["verification"]["verified"])
        ear = None if r_first is None else (100.0 if r_first["decision"] == APPROVE else 0.0)
        rec = {
            "method": method, "case_id": cid, "contract_type": case["contract_type"],
            "jurisdiction": case["jurisdiction"], "split": case["split"],
            "ccs": v0["ccs"], "cci": v0["cci"], "lrc": v0.get("lrc"), "hr": h0["hr"],
            "n_statements": h0["n_statements"], "n_flags": len(flags),
            "n_acc": n_acc, "n_rej": n_rej, "dispositioned": bool(flags) and (n_acc + n_rej) == len(flags),
            "first_decision": rv0.get("decision"), "final_decision": rvL.get("decision"),
            "iterations": last["iteration"],
            "hre": None if r_last is None else (0 if r_last["decision"] == APPROVE else (r_last.get("n_edits") or 0)),
            "lvs": lvs, "ear": ear,
            "ts": trust_score(v0["ccs"], ear, lvs, cfg.weights) if lvs is not None and ear is not None else None,
            "quality_q": rvL.get("quality_q"), "minutes": rvL.get("minutes"),
            "clause_cov": {c: (c in v0["verified"]) for c in v0.get("scored_ids", v0["clause_ids"])},
            "all_cov": {c: (c in v0["verified"]) for c in v0["clause_ids"]},
            "clause_names": dict(zip(v0["clause_ids"], v0["clause_names"])),
            "gt_presence": rv0.get("gt_presence") or {},
            "timings": first.get("timings") or {},
        }
        recs.append(rec)
    return recs


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def table_overall(recs, methods):
    rows = []
    for m in methods:
        R = [r for r in recs if r["method"] == m]
        row = {"Method": m, "n": len(R)}
        for k in METRICS:
            mu, lo, hi = bootstrap_ci([r[k] for r in R])
            row[k] = mu
            row[k + "_ci"] = (lo, hi)
        rows.append(row)
    return rows


def table_clause(recs, methods):
    names, cov = {}, defaultdict(lambda: defaultdict(list))
    for r in recs:
        names.update(r["clause_names"])
        for c, ok in r["clause_cov"].items():
            cov[c][r["method"]].append(ok)
    rows = []
    for c in names:
        row = {"Clause": names[c]}
        for m in methods:
            v = cov[c][m]
            row[m] = 100.0 * np.mean(v) if v else float("nan")
            row[m + "_n"] = len(v)
        rows.append(row)
    pooled = {"Clause": "All clauses (pooled)"}
    for m in methods:
        allv = [ok for r in recs if r["method"] == m for ok in r["clause_cov"].values()]
        pooled[m] = 100.0 * np.mean(allv) if allv else float("nan")
    rows.append(pooled)
    # CCS (Eq. 10) is a per-contract percentage averaged over contracts. It equals the
    # pooled row only when every contract has the same number of mandatory clauses
    # (jurisdiction overlays add clauses), so both rows are reported.
    per_contract = {"Clause": "Per-contract mean (= CCS in Table 3)"}
    for m in methods:
        vals = [100.0 * np.mean(list(r["clause_cov"].values())) for r in recs
                if r["method"] == m and r["clause_cov"]]
        per_contract[m] = float(np.mean(vals)) if vals else float("nan")
    rows.append(per_contract)
    return rows


def table_hallucination(recs, methods):
    rows = []
    for m in methods:
        R = [r for r in recs if r["method"] == m]
        st = sum(r["n_statements"] for r in R)
        fl = sum(r["n_flags"] for r in R)
        D = [r for r in R if r["dispositioned"]]
        acc, rej = sum(r["n_acc"] for r in D), sum(r["n_rej"] for r in D)
        rows.append({"Method": m, "Contracts": len(R), "Atomic statements": st,
                     "Flagged": fl, "HR (%)": 100 * fl / st if st else float("nan"),
                     "Dispositioned flags": acc + rej, "Accepted": acc, "Rejected": rej,
                     "HAR (%)": 100 * acc / (acc + rej) if acc + rej else float("nan"),
                     "Harmful rate (% of statements in dispositioned contracts)":
                         100 * rej / sum(r["n_statements"] for r in D) if D else float("nan")})
    return rows


def table_decisions(recs, methods):
    rows = []
    for m in methods:
        R = [r for r in recs if r["method"] == m]
        f = Counter(r["first_decision"] for r in R)
        fin = Counter(r["final_decision"] for r in R)
        it = Counter(r["iterations"] for r in R)
        rows.append({"Method": m, "n": len(R),
                     **{f"First-pass {k}": f[k] for k in (APPROVE, APPROVE_WITH_MOD, REJECT)},
                     **{f"Final {k}": fin[k] for k in (APPROVE, APPROVE_WITH_MOD, REJECT)},
                     **{f"Converged at t={t}": it[t] for t in sorted(it)}})
    return rows


def table_revision(recs, methods):
    rows = []
    for m in methods:
        h = [r["hre"] for r in recs if r["method"] == m and r["hre"] is not None]
        if not h:
            continue
        rows.append({"Method": m, "n": len(h), "No edits": sum(x == 0 for x in h),
                     "1-2 edits": sum(1 <= x <= 2 for x in h),
                     "3-5 edits": sum(3 <= x <= 5 for x in h), ">5 edits": sum(x > 5 for x in h),
                     "Mean": float(np.mean(h)), "Median": float(statistics.median(h)),
                     "Max": int(max(h))})
    return rows


def table_trust(recs, methods, cfg):
    rows = []
    wc, we, wl = cfg.weights
    for m in methods:
        R = [r for r in recs if r["method"] == m and r["lvs"] is not None]
        if not R:
            continue
        ccs, ear, lvs = _mean([r["ccs"] for r in R]), _mean([r["ear"] for r in R]), _mean([r["lvs"] for r in R])
        lv = Counter(trust_level(r["ts"], cfg.theta_high, cfg.theta_med) for r in R)
        rows.append({"Method": m, "n": len(R), "CCS": ccs, "w_C*CCS": wc * ccs,
                     "EAR": ear, "w_E*EAR": we * ear, "LVS%": 100 * lvs, "w_L*LVS": wl * 100 * lvs,
                     "TS": trust_score(ccs, ear, lvs, cfg.weights),
                     "High": lv["High"], "Medium": lv["Medium"], "Low": lv["Low"]})
    return rows


def table_confusion(recs, methods):
    """Verifier vs expert clause-presence labels. Positive = clause present."""
    rows = []
    for m in methods:
        tp = fp = fn = tn = 0
        for r in recs:
            if r["method"] != m:
                continue
            for c, pred in r["all_cov"].items():
                if c not in r["gt_presence"]:
                    continue
                act = bool(r["gt_presence"][c])
                tp += pred and act; fp += pred and not act
                fn += (not pred) and act; tn += (not pred) and (not act)
        n = tp + fp + fn + tn
        if not n:
            continue
        p = tp / (tp + fp) if tp + fp else float("nan")
        rc = tp / (tp + fn) if tp + fn else float("nan")
        rows.append({"Method": m, "Decisions": n, "TP (pred present, present)": tp,
                     "FP (pred present, absent)": fp, "FN (pred missing, present)": fn,
                     "TN (pred missing, absent)": tn, "Precision": p, "Recall": rc,
                     "F1": 2 * p * rc / (p + rc) if p + rc else float("nan"),
                     "Accuracy": (tp + tn) / n})
    return rows


def table_by_type(recs, methods, cfg):
    rows = []
    for m in methods:
        for ct in sorted({r["contract_type"] for r in recs}):
            R = [r for r in recs if r["method"] == m and r["contract_type"] == ct]
            if not R:
                continue
            L = [r for r in R if r["lvs"] is not None]
            ccs, ear, lvs = _mean([r["ccs"] for r in R]), _mean([r["ear"] for r in R]), _mean([r["lvs"] for r in L])
            rows.append({"Method": m, "Contract type": ct, "n": len(R), "CCS": ccs, "EAR": ear,
                         "LVS%": 100 * lvs,
                         "TS": trust_score(_mean([r["ccs"] for r in L]), _mean([r["ear"] for r in L]),
                                           lvs, cfg.weights) if L else float("nan")})
    return rows


def table_runtime(recs, methods):
    rows = []
    for m in methods:
        T = [r["timings"] for r in recs if r["method"] == m and r["timings"]]
        if not T:
            continue
        row = {"Method": m, "n": len(T)}
        tot = []
        for k in ("generation", "verification", "hallucination", "logging"):
            v = [t.get(k, 0.0) for t in T]
            row[f"{k} mean (s)"], row[f"{k} sd (s)"] = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        tot = [sum(t.values()) for t in T]
        row["total mean (s)"], row["total sd (s)"] = float(np.mean(tot)), float(np.std(tot, ddof=1)) if len(tot) > 1 else 0.0
        rows.append(row)
    return rows


def significance(recs, methods, reference: str):
    """Paired bootstrap of `reference` vs each other method on per-case metrics,
    Bonferroni-corrected over the six reported metrics."""
    keys = ["ccs", "hr", "lvs", "ear", "hre", "ts"]
    by = {(r["method"], r["case_id"]): r for r in recs}
    cases = sorted({r["case_id"] for r in recs})
    rows = []
    for m in methods:
        if m == reference:
            continue
        for k in keys:
            a = [by[(reference, c)][k] if (reference, c) in by else None for c in cases]
            b = [by[(m, c)][k] if (m, c) in by else None for c in cases]
            t = paired_bootstrap(a, b)
            rows.append({"Comparison": f"{reference} vs {m}", "Metric": k, "n": t["n"],
                         "Difference": t["diff"], "p": t["p"],
                         "p (Bonferroni, m=6)": bonferroni(t["p"], len(keys))})
    return rows


def reliability(store: Store) -> dict:
    """Inter-rater agreement on drafts that received a second (non-primary) review."""
    dec_a, dec_b, lvs_pairs = [], [], []
    for d in store.drafts():
        revs = store.reviews(d["draft_id"], primary_only=False)
        prim = [r for r in revs if r["is_primary"]]
        sec = [r for r in revs if not r["is_primary"]]
        if not prim or not sec:
            continue
        a, b = prim[0], sec[0]
        dec_a.append(a["decision"]); dec_b.append(b["decision"])
        la, lb = _lvs(a, d["verification"]["verified"]), _lvs(b, d["verification"]["verified"])
        if la is not None and lb is not None:
            lvs_pairs.append((la, lb))
    return {"n_double_reviewed": len(dec_a),
            "decision_cohen_kappa": cohen_kappa(dec_a, dec_b) if dec_a else float("nan"),
            "decision_gwet_ac1": gwet_ac1(dec_a, dec_b) if dec_a else float("nan"),
            "lvs_icc_2_1": icc_2_1(lvs_pairs) if len(lvs_pairs) > 1 else float("nan"),
            "n_lvs_pairs": len(lvs_pairs)}


def calibration(recs, method: str, cfg, split: str = "dev") -> dict | None:
    R = [r for r in recs if r["method"] == method and r["split"] == split
         and r["quality_q"] is not None and r["lvs"] is not None]
    if len(R) < 10:
        return None
    X = np.array([[r["ccs"], r["ear"], 100 * r["lvs"]] for r in R])
    q = np.array([r["quality_q"] for r in R])
    out = cv_calibrate(X, q, seed=cfg.seed)
    out["sensitivity"] = sensitivity(X, cfg.weights, cfg.theta_high, cfg.theta_med)
    return out


# ---------------------------------------------------------------- output
def _fmt(v):
    if isinstance(v, float):
        return "–" if np.isnan(v) else f"{v:.2f}"
    if isinstance(v, tuple):
        return f"[{_fmt(v[0])}, {_fmt(v[1])}]"
    return str(v)


def _md(title, rows):
    if not rows:
        return f"## {title}\n\n(no data yet)\n"
    cols = list(rows[0].keys())
    for r in rows[1:]:
        cols += [c for c in r if c not in cols]
    out = [f"## {title}\n", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def evaluate(store: Store, cfg: THVConfig, out_dir: str | Path, reference: str | None = None,
             split: str | None = "test", require_review: bool = True) -> dict:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    all_recs = case_records(store, cfg, require_review)
    recs = [r for r in all_recs if split is None or r["split"] == split]
    methods = sorted({r["method"] for r in all_recs}) or store.methods()
    tables = {
        "Table 3 - Overall performance (mean, 95% bootstrap CI)": table_overall(recs, methods),
        "Table 4 - Clause-level completeness (%)": table_clause(recs, methods),
        "Table 5 - Hallucination analysis": table_hallucination(recs, methods),
        "Table 6 - Expert decisions and HITL iterations": table_decisions(recs, methods),
        "Table 7 - Human revision effort": table_revision(recs, methods),
        "Table 8 - Trust Score decomposition": table_trust(recs, methods, cfg),
        "Table 10 - Clause verifier vs expert labels": table_confusion(recs, methods),
        "Table 11 - Performance by contract type": table_by_type(recs, methods, cfg),
        "Table 12/13 - Runtime per stage": table_runtime(recs, methods),
    }
    if reference and reference in methods:
        tables["Significance - paired bootstrap"] = significance(recs, methods, reference)
    rel = reliability(store)
    cal = calibration(all_recs, reference, cfg) if reference else None
    md = [f"# THV evaluation\n\nCases with a completed final review, split = {split or 'all'}. "
          f"Methods: {', '.join(methods)}.\n"]
    for title, rows in tables.items():
        md.append(_md(title, rows))
        slug = title.split(" - ")[0].lower().replace(" ", "_").replace("/", "_")
        if rows:
            cols = list(dict.fromkeys(k for r in rows for k in r))
            with open(out / f"{slug}.csv", "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows([{k: (json.dumps(v) if isinstance(v, (tuple, list)) else v)
                              for k, v in r.items()} for r in rows])
    md.append("## Reliability\n\n```json\n" + json.dumps(rel, indent=2) + "\n```\n")
    md.append("## Weight calibration (dev split)\n\n```json\n" +
              (json.dumps(cal, indent=2) if cal else "not enough dev-split reviews with a quality score (need >= 10)") +
              "\n```\n")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(
        {"split": split, "require_review": require_review, "methods": methods, "n_records": len(recs),
         "tables": tables, "reliability": rel, "calibration": cal}, indent=2, default=float), encoding="utf-8")
    return {"tables": tables, "reliability": rel, "calibration": cal, "n_records": len(recs)}
