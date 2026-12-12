"""Benchmark THV's components against lawyer labels in public datasets.

bench_verifier  Clause verifier (Section 3.3) vs CUAD's expert clause annotations.
                Exemplars come from part of the CUAD train split, thresholds are tuned
                on the rest of the train split ("dev"), and results are reported on the
                official CUAD test split.
                Variants: {description only, description + exemplars} x {one global
                threshold, one threshold per category}, plus the trivial baseline
                "always present".
bench_support   Support scorer of the hallucination assessor (Eq. 13-14) vs
                ContractNLI: is a statement (hypothesis) entailed by the contract?
                delta is tuned on the dev split; results on the test split.
                Variants: similarity only, NLI only, combined; plus "always supported".
All test metrics carry 95% bootstrap confidence intervals, resampling documents.
The recommended thresholds written to thresholds.json are chosen on dev data only.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from .clauses import MandatoryClause
from .datasets import load_contractnli, load_cuad, load_cuad_descriptions, sentence_around
from .derive import SKIP_CUAD, cuad_rates, slug
from .segment import extract_clauses

BOOT = 1000
METRIC_KEYS = ("precision", "recall", "f1", "accuracy", "auroc")


# ---------------------------------------------------------------- metrics
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (tp + fp) and (tp + fn) and (p + r) else float("nan")
    return p, r, f


def auroc(scores, labels) -> float:
    s, y = np.asarray(scores, float).ravel(), np.asarray(labels, bool).ravel()
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_threshold(scores, labels, grid=None):
    s, y = np.asarray(scores, float).ravel(), np.asarray(labels, bool).ravel()
    grid = np.unique(np.round(s, 3)) if grid is None else grid
    best = (float("nan"), -1.0)
    for t in grid:
        pred = s >= t
        f = prf((pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum())[2]
        if not np.isnan(f) and f > best[1]:
            best = (float(t), float(f))
    return best


def _metrics(pred, y, scores=None) -> dict:
    pred, y = np.asarray(pred, bool).ravel(), np.asarray(y, bool).ravel()
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    p, r, f = prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": tp + fp + fn + tn,
            "precision": p, "recall": r, "f1": f, "accuracy": (tp + tn) / max(1, tp + fp + fn + tn),
            "auroc": auroc(scores, y) if scores is not None else float("nan")}


def confusion(scores, labels, t):
    """Kept for callers that pass a single threshold."""
    s = np.asarray(scores, float)
    return {"threshold": t, **_metrics(s >= t, labels, s)}


def _with_ci(pred, y, scores, seed=42, boot=BOOT) -> dict:
    """Metrics on (docs x items) matrices plus 95% CIs from resampling documents (rows)."""
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    S = None if scores is None else np.asarray(scores, float)
    m = _metrics(pred, y, S)
    rng = np.random.default_rng(seed)
    n = pred.shape[0]
    samples = {k: [] for k in METRIC_KEYS}
    for _ in range(boot):
        idx = rng.integers(0, n, n)
        b = _metrics(pred[idx], y[idx], None if S is None else S[idx])
        for k in METRIC_KEYS:
            if not np.isnan(b[k]):
                samples[k].append(b[k])
    m["ci95"] = {k: ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 10 else None)
                 for k, v in samples.items()}
    return m


# ---------------------------------------------------------------- verifier on CUAD
def _score_matrix(contracts, clauses, encoder, use_exemplars, extracted, log=None):
    """docs x categories matrix of max similarity between clause representations and
    the contract's extracted clauses (Eq. 7-8, with optional exemplars)."""
    keys, owner = [], []
    for i, m in enumerate(clauses):
        for t in (m.canonical, *(m.exemplars if use_exemplars else ())):
            keys.append(t); owner.append(i)
    owner = np.asarray(owner)
    M = np.zeros((len(contracts), len(clauses)))
    for r, c in enumerate(contracts):
        if c.id not in extracted:
            extracted[c.id] = extract_clauses(c.text, encoder)
            if log and len(extracted) % 25 == 0:
                log(f"[verifier]   {len(extracted)} contracts segmented and encoded")
        ext = extracted[c.id]
        K = encoder.sim(keys, ext) if ext else np.zeros((len(keys), 1))
        for i in range(len(clauses)):
            M[r, i] = K[owner == i].max()
    return M


def bench_verifier(cuad_path, encoder, k_exemplars: int = 8, n_dev: int = 80,
                   min_test_prevalence: float = 0.05, expected_threshold: float = 0.5,
                   seed: int = 42, limit: int | None = None, log=print) -> dict:
    rng = random.Random(seed)
    cuad = load_cuad(cuad_path)
    desc = load_cuad_descriptions(cuad_path)
    train = [c for c in cuad if c.split == "train"]
    test = [c for c in cuad if c.split == "test"]
    rng.shuffle(train)
    dev, pool = train[:n_dev], train[n_dev:]
    if limit:
        dev, test = dev[:limit], test[:limit]
    cats = [k for k in cuad[0].labels if k not in SKIP_CUAD]
    prev = {k: np.mean([bool(c.labels.get(k)) for c in test]) for k in cats}
    cats = [k for k in cats if prev[k] >= min_test_prevalence]
    svc_rates, _ = cuad_rates(cuad, lambda c: c.is_service)
    expected = [k for k in cats if svc_rates.get(k, 0) >= expected_threshold]
    clauses = []
    for k in cats:
        ex = []
        for c in pool:
            if c.labels.get(k):
                st, txt = c.labels[k][0]
                ex.append(sentence_around(c.text, st, txt))
        ex = [e for e in dict.fromkeys(ex) if len(e.split()) >= 4]
        ex = rng.sample(ex, min(k_exemplars, len(ex)))
        clauses.append(MandatoryClause(slug(k), k, desc.get(k, k), "", "expected", tuple(ex)))

    Yd = np.array([[bool(c.labels.get(k)) for k in cats] for c in dev])
    Yt = np.array([[bool(c.labels.get(k)) for k in cats] for c in test])
    exp_idx = [cats.index(k) for k in expected]
    svc_rows = [i for i, c in enumerate(test) if c.is_service]
    extracted, results, t0 = {}, {}, time.perf_counter()

    def add(name, Pt, St, Pd, thresholds, extra=None):
        res = {"test": _with_ci(Pt, Yt, St, seed),
               "dev": _metrics(Pd, Yd, None if St is None else Sd_cur),
               "test_expected_service_clauses": _with_ci(Pt[:, exp_idx], Yt[:, exp_idx],
                                                         None if St is None else St[:, exp_idx], seed),
               "test_service_type": _metrics(Pt[svc_rows], Yt[svc_rows],
                                             None if St is None else St[svc_rows]) if svc_rows else None,
               "thresholds": thresholds,
               "per_category": []}
        for i, k in enumerate(cats):
            res["per_category"].append({"category": k, "test_prevalence": float(Yt[:, i].mean()),
                                        "threshold": thresholds.get(k) if isinstance(thresholds, dict) else thresholds,
                                        **_metrics(Pt[:, i], Yt[:, i], None if St is None else St[:, i])})
        res.update(extra or {})
        results[name] = res

    # Trivial baseline: every clause always "present"
    Sd_cur = None
    add("always present (trivial baseline)", np.ones_like(Yt), None, np.ones_like(Yd), "n/a")

    reps = {}
    for rep, use_ex in (("description only", False), ("description + exemplars", True)):
        log(f"[verifier] {rep}: scoring {len(dev)} dev + {len(test)} test contracts ...")
        Sd = _score_matrix(dev, clauses, encoder, use_ex, extracted, log)
        St = _score_matrix(test, clauses, encoder, use_ex, extracted, log)
        Sd_cur = Sd
        tau, dev_f1 = best_threshold(Sd, Yd)
        add(f"{rep}, global threshold", St >= tau, St, Sd >= tau, tau,
            {"dev_f1": dev_f1, "dev_auroc": auroc(Sd, Yd)})
        taus = {}
        for i, k in enumerate(cats):
            t_, _ = best_threshold(Sd[:, i], Yd[:, i])
            taus[k] = tau if np.isnan(t_) else t_
        tv = np.array([taus[k] for k in cats])
        add(f"{rep}, per-category thresholds", St >= tv, St, Sd >= tv, taus,
            {"dev_f1": _metrics(Sd >= tv, Yd)["f1"], "dev_auroc": auroc(Sd, Yd)})
        reps[rep] = {"use_exemplars": use_ex, "dev_auroc": auroc(Sd, Yd), "global_tau": tau,
                     "per_category_tau": {slug(k): v for k, v in taus.items()}}

    # Recommendation, chosen on dev data only: per-category thresholds on the
    # representation with the higher dev AUROC.
    best_rep = max(reps, key=lambda r: reps[r]["dev_auroc"])
    rec = {"variant": f"{best_rep}, per-category thresholds", "rule":
           "representation with the higher dev AUROC; one threshold per category tuned for dev F1",
           **reps[best_rep]}
    return {"component": "clause verifier", "dataset": "CUAD", "encoder": getattr(encoder, "name", "?"),
            "n_exemplar_pool": len(pool), "n_dev": len(dev), "n_test": len(test),
            "n_test_service_type": len(svc_rows), "categories": cats,
            "expected_service_categories": expected, "bootstrap_resamples": BOOT,
            "seconds": time.perf_counter() - t0, "recommended": rec, "representations": reps,
            "results": results}


# ---------------------------------------------------------------- support scorer on ContractNLI
def _pair_scores(docs, hyps, encoder, nli, top_k, log):
    """For each document: arrays (n_hyp x k) of cosine sims and NLI entailment
    probabilities for the k spans most similar to each hypothesis."""
    keys = sorted(hyps)
    H = [hyps[k]["hypothesis"] for k in keys]
    sims, probs, labels = [], [], []
    for n, d in enumerate(docs, 1):
        spans = [s.strip() for s in d.spans if len(s.split()) >= 3] or [d.text[:1000]]
        sim = np.clip(encoder.sim(H, spans), 0, 1)
        k = min(top_k, len(spans)) if top_k else len(spans)
        cand = np.argsort(-sim, axis=1)[:, :k]
        prem = [spans[j] for row in cand for j in row]
        hyp = [H[i] for i, row in enumerate(cand) for _ in row]
        p = np.clip(nli.entail_prob(prem, hyp), 0, 1).reshape(len(H), k)
        s = np.take_along_axis(sim, cand, axis=1)
        if k < top_k:                                  # pad so arrays stack
            pad = ((0, 0), (0, top_k - k))
            s, p = np.pad(s, pad), np.pad(p, pad)
        sims.append(s); probs.append(p)
        labels.append([d.labels[key] for key in keys])
        if n % 20 == 0:
            log(f"[support]   {n}/{len(docs)} documents")
    return np.stack(sims), np.stack(probs), np.array(labels), keys


def _support(S, P, alpha):
    """docs x hyps matrix of supp (Eq. 13-14)."""
    return np.max((S ** alpha) * (P ** (1 - alpha)), axis=2)


def bench_support(cnli_path, encoder, nli, top_k: int = 5, limit: int | None = None,
                  alphas=(1.0, 0.0, 0.5), seed: int = 42, log=print) -> dict:
    docs, hyps = load_contractnli(cnli_path)
    dev = [d for d in docs if d.split == "dev"]
    test = [d for d in docs if d.split == "test"]
    if limit:
        dev, test = dev[:limit], test[:limit]
    t0 = time.perf_counter()
    log(f"[support] scoring {len(dev)} dev + {len(test)} test NDAs x {len(hyps)} hypotheses ...")
    Sd, Pd, Ld, keys = _pair_scores(dev, hyps, encoder, nli, top_k, log)
    St, Pt, Lt, _ = _pair_scores(test, hyps, encoder, nli, top_k, log)
    Yd, Yt = Ld == "Entailment", Lt == "Entailment"
    Ct = Lt == "Contradiction"
    names = {1.0: "similarity only (alpha=1)", 0.0: "NLI only (alpha=0)", 0.5: "combined (alpha=0.5)"}
    res = {}

    def contra_rate(pred, seed=seed):
        acc = pred[Ct]
        if not acc.size:
            return None, None
        rng = np.random.default_rng(seed)
        rows = [i for i in range(pred.shape[0]) if Ct[i].any()]
        b = []
        for _ in range(BOOT):
            idx = rng.choice(rows, len(rows))
            b.append(pred[idx][Ct[idx]].mean())
        return float(acc.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

    pred = np.ones_like(Yt)
    rate, ci = contra_rate(pred)
    res["always supported (trivial baseline)"] = {
        "alpha": None, "delta_tuned_on_dev": None, "test": _with_ci(pred, Yt, None, seed),
        "contradicted_accepted_as_supported": rate, "contradicted_accepted_ci95": ci,
        "n_contradicted": int(Ct.sum()), "per_hypothesis": []}
    for a in alphas:
        sd, st = _support(Sd, Pd, a), _support(St, Pt, a)
        delta, dev_f1 = best_threshold(sd, Yd)
        pred = st >= delta
        rate, ci = contra_rate(pred)
        per = []
        for j, key in enumerate(keys):
            per.append({"hypothesis": key, "topic": hyps[key]["short_description"], "threshold": delta,
                        **_metrics(pred[:, j], Yt[:, j], st[:, j])})
        dev_pred = sd >= delta
        res[names.get(a, f"alpha={a}")] = {
            "alpha": a, "delta_tuned_on_dev": delta, "dev_f1": dev_f1, "dev_auroc": auroc(sd, Yd),
            "dev_contradicted_accepted": float(dev_pred[Ld == "Contradiction"].mean()) if (Ld == "Contradiction").any() else None,
            "test": _with_ci(pred, Yt, st, seed),
            "contradicted_accepted_as_supported": rate, "contradicted_accepted_ci95": ci,
            "n_contradicted": int(Ct.sum()), "per_hypothesis": per}
    return {"component": "hallucination support scorer", "dataset": "ContractNLI",
            "encoder": getattr(encoder, "name", "?"), "nli": getattr(nli, "name", "?"), "top_k": top_k,
            "n_dev": len(dev), "n_test": len(test), "positive": "Entailment", "bootstrap_resamples": BOOT,
            "seconds": time.perf_counter() - t0, "results": res}


# ---------------------------------------------------------------- thresholds for the pipeline
def thresholds_from(results: list[dict]) -> dict:
    out = {"source": "thv bench (chosen on dev data only)"}
    for b in results:
        if b["dataset"] == "CUAD":
            out["verifier"] = b["recommended"]
            out["verifier_alternatives"] = b["representations"]
        elif b["dataset"] == "ContractNLI":
            out["support"] = {name: {"alpha": v["alpha"], "delta": v["delta_tuned_on_dev"],
                                     "dev_f1": v.get("dev_f1"), "dev_auroc": v.get("dev_auroc"),
                                     "dev_contradicted_accepted": v.get("dev_contradicted_accepted")}
                              for name, v in b["results"].items() if v.get("alpha") is not None}
    return out


# ---------------------------------------------------------------- reporting
def _f(x, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{100 * x:.1f}" if pct else (f"{x:.3f}" if isinstance(x, float) else str(x))


def _ci(m, k, pct=True):
    v = _f(m.get(k), pct)
    ci = (m.get("ci95") or {}).get(k)
    if not ci:
        return v
    return f"{v} [{_f(ci[0], pct)}, {_f(ci[1], pct)}]"


def report(results: list[dict], out_dir: str | Path, note: str = "") -> Path:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    meta = {"note": note, "not_results": ("STAND-IN" in note.upper() or "LIMITED" in note.upper()),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "bench_results.json").write_text(json.dumps({"meta": meta, "benchmarks": results}, indent=2,
                                                       default=float), encoding="utf-8")
    (out / "thresholds.json").write_text(json.dumps(thresholds_from(results), indent=2, default=float),
                                         encoding="utf-8")
    L = ["# THV component benchmarks on lawyer-annotated public data\n"]
    if note:
        L.append(f"> {note}\n")
    for r in results:
        L.append(f"## {r['component']} vs {r['dataset']}\n")
        meta = {k: v for k, v in r.items() if k not in ("results", "categories", "component", "dataset",
                                                         "recommended", "representations",
                                                         "expected_service_categories")}
        L.append("Run: " + ", ".join(f"{k}={_f(v) if isinstance(v, float) else v}" for k, v in meta.items()) + "\n")
        L.append("Test split, mean [95% bootstrap CI over documents].\n")
        L.append("| Variant | Threshold | Precision % | Recall % | F1 % | Accuracy % | AUROC | TP | FP | FN | TN |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for name, v in r["results"].items():
            t = v["test"]
            th = v.get("thresholds", v.get("delta_tuned_on_dev"))
            th = "per category" if isinstance(th, dict) else _f(th)
            L.append(f"| {name} | {th} | {_ci(t, 'precision')} | {_ci(t, 'recall')} | {_ci(t, 'f1')} | "
                     f"{_ci(t, 'accuracy')} | {_ci(t, 'auroc', False)} | {t['tp']} | {t['fp']} | {t['fn']} | {t['tn']} |")
        L.append("")
        if r["dataset"] == "CUAD":
            L.append(f"Only the {len(r['expected_service_categories'])} clauses in the service-agreement "
                     f"expected list ({', '.join(r['expected_service_categories'])}):\n")
            L.append("| Variant | Precision % | Recall % | F1 % | Accuracy % | AUROC |")
            L.append("|---|---|---|---|---|---|")
            for name, v in r["results"].items():
                t = v["test_expected_service_clauses"]
                L.append(f"| {name} | {_ci(t, 'precision')} | {_ci(t, 'recall')} | {_ci(t, 'f1')} | "
                         f"{_ci(t, 'accuracy')} | {_ci(t, 'auroc', False)} |")
            L.append("")
            rec = r["recommended"]
            L.append(f"**Recommended for the pipeline (chosen on dev data):** {rec['variant']} "
                     f"(dev AUROC {_f(rec['dev_auroc'])}). Written to thresholds.json.\n")
        else:
            for name, v in r["results"].items():
                if v.get("contradicted_accepted_as_supported") is not None:
                    ci = v.get("contradicted_accepted_ci95")
                    cis = f" [{_f(ci[0], True)}, {_f(ci[1], True)}]" if ci else ""
                    L.append(f"- {name}: {_f(v['contradicted_accepted_as_supported'], True)}%{cis} of the "
                             f"{v['n_contradicted']} contradicted statements accepted as supported.")
            L.append("")
        best = [k for k in r["results"] if not k.startswith(("always", "trivial"))][-1]
        last = r["results"][best]
        rows = last.get("per_category") or last.get("per_hypothesis")
        key = "category" if "per_category" in last else "topic"
        L.append(f"Per {key} ({best}):\n")
        L.append(f"| {key.title()} | Prevalence % | Precision % | Recall % | F1 % | AUROC |" if key == "category"
                 else "| Topic | Precision % | Recall % | F1 % | AUROC |")
        L.append("|---|---|---|---|---|---|" if key == "category" else "|---|---|---|---|---|")
        for p in rows:
            if key == "category":
                L.append(f"| {p['category']} | {_f(p['test_prevalence'], 1)} | {_f(p['precision'], 1)} | "
                         f"{_f(p['recall'], 1)} | {_f(p['f1'], 1)} | {_f(p['auroc'])} |")
            else:
                L.append(f"| {p['topic']} | {_f(p['precision'], 1)} | {_f(p['recall'], 1)} | "
                         f"{_f(p['f1'], 1)} | {_f(p['auroc'])} |")
        L.append("")
    path = out / "bench_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
