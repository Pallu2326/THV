"""Turn measured outputs into paper assets: LaTeX tables, figures and number macros.

  thv paper-assets --prevalence thv/data/clause_repository_prevalence.json \\
                   --bench bench/bench_results.json --results results/results.json \\
                   --out paper/generated

Every number in the generated files is read from those JSON files; nothing is typed
by hand, so the paper text (via macros.tex) and the tables cannot drift apart.
If the benchmark was run with stand-in models or --limit, macros.tex sets
\\THVnotresults and the paper prints a red "not results" banner.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# Validated categorical palette (first three slots pass all-pairs CVD checks)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e6e5e1", "#b9b8b2"


def _nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _pct(x, d=1):
    return "--" if _nan(x) else f"{100 * x:.{d}f}"


def _num(x, d=3):
    return "--" if _nan(x) else f"{x:.{d}f}"


def _tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        s = s.replace(a, b)
    return s


def _macro_name(*parts) -> str:
    import re
    text = re.sub(r"(?i)\bf1\b", "Fone", " ".join(parts)).replace("+", " plus ")
    words = re.sub(r"[^A-Za-z ]+", " ", text).split()
    return "THV" + "".join(w.capitalize() for w in words)


def _table(path: Path, caption: str, label: str, cols: str, header: list[str], rows: list[list[str]],
           note: str = "", size: str = r"\small"):
    L = [r"\begin{table}[!ht]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
         rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    L += [" & ".join(r) + r" \\" for r in rows]
    L += [r"\bottomrule", r"\end{tabular}"]
    if note:
        L += [r"\par\smallskip", rf"\parbox{{0.95\linewidth}}{{\footnotesize {note}}}"]
    L.append(r"\end{table}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- figures
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, path, plt):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 9,
                         "axes.labelcolor": INK2, "text.color": INK, "pdf.fonttype": 42})
    return plt


def fig_prevalence(rows, threshold, title, path):
    """Horizontal bars, sorted; expected clauses in blue, the rest muted; threshold line."""
    plt = _plt()
    rows = sorted(rows, key=lambda r: r["rate"])
    h = max(2.2, 0.17 * len(rows) + 0.6)
    fig, ax = plt.subplots(figsize=(3.4, h))
    y = range(len(rows))
    cols = [BLUE if r["expected"] else MUTED for r in rows]
    ax.barh(list(y), [100 * r["rate"] for r in rows], color=cols, height=0.62, edgecolor="white", linewidth=1)
    ax.axvline(100 * threshold, color=INK2, linewidth=0.9, linestyle=(0, (3, 2)))
    ax.text(100 * threshold, -0.9, f" {threshold:.0%} rule", color=INK2, fontsize=7, va="top")
    ax.set_yticks(list(y), [r["label"] for r in rows], fontsize=7)
    ax.set_xlim(0, 100); ax.set_xlabel("Contracts containing the clause (%)")
    _style(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="expected (in list)"), Patch(color=MUTED, label="below threshold")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7, frameon=False)
    ax.set_title(title, loc="left", color=INK, pad=16)
    _save(fig, path, plt)


def fig_grouped(labels, series: dict[str, list[float]], xlabel, title, path, xmax=100):
    """Horizontal grouped bars for <= 3 series, with hatching as secondary encoding
    (print / grayscale) and value labels."""
    plt = _plt()
    names = list(series)[:3]
    colors, hatches = [BLUE, ORANGE, AQUA], ["", "////", "\\\\\\\\"]
    n, k = len(labels), len(names)
    bh = 0.8 / k
    fig, ax = plt.subplots(figsize=(3.4, max(1.6, 0.22 * n * k + 0.8)))
    for i, name in enumerate(names):
        vals = series[name]
        ys = [j + (i - (k - 1) / 2) * bh for j in range(n)]
        bars = ax.barh(ys, [0 if _nan(v) else v for v in vals], height=bh * 0.9, color=colors[i],
                       hatch=hatches[i], edgecolor="white", linewidth=0.8, label=name)
        for yy, v in zip(ys, vals):
            ax.text((0 if _nan(v) else v) + xmax * 0.01, yy, "--" if _nan(v) else f"{v:.1f}",
                    va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(range(n), labels, fontsize=7); ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.12); ax.set_xlabel(xlabel); ax.set_title(title, loc="left")
    _style(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01 if not title else 1.08), ncol=1, fontsize=7,
              frameon=False)
    _save(fig, path, plt)


def fig_ci(methods, panels: dict[str, tuple[list, list, list]], path):
    """Small multiples (one axis each): mean with 95% CI per method."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels) / 1.6, 0.35 * len(methods) + 1.0),
                             sharey=True)
    axes = axes if len(panels) > 1 else [axes]
    for ax, (title, (mu, lo, hi)) in zip(axes, panels.items()):
        ok = [(m, l, h) for m, l, h in zip(mu, lo, hi) if not _nan(m)]
        span = (max(h for _, _, h in ok) - min(l for _, l, _ in ok)) if ok else 1
        span = span or max(1.0, abs(ok[0][0]) * 0.05) if ok else 1
        for j, (m, l, h) in enumerate(zip(mu, lo, hi)):
            if _nan(m):
                continue
            ax.plot([l, h], [j, j], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.plot([m], [j], "o", color=BLUE, markersize=5, markeredgecolor="white", markeredgewidth=1)
            ax.text(h + 0.04 * span, j, f"{m:.1f}", fontsize=6.5, color=INK2, va="center")
        if ok:
            ax.set_xlim(min(l for _, l, _ in ok) - 0.15 * span, max(h for _, _, h in ok) + 0.35 * span)
        ax.set_ylim(len(mu) - 0.5, -0.5)
        ax.set_title(title, loc="left"); _style(ax)
    axes[0].set_yticks(range(len(methods)), methods, fontsize=7)
    _save(fig, path, plt)


# ---------------------------------------------------------------- benchmark assets
def _cell(t: dict, k: str, pct=True) -> str:
    v = (_pct(t.get(k)) if pct else _num(t.get(k)))
    ci = (t.get("ci95") or {}).get(k)
    if not ci:
        return v
    lo, hi = (_pct(ci[0]), _pct(ci[1])) if pct else (_num(ci[0]), _num(ci[1]))
    return f"{v} {{\\scriptsize[{lo}, {hi}]}}"


def _short(name: str) -> str:
    return (name.replace("description + exemplars", "desc.\\ + exemplars")
                .replace("description only", "desc.\\ only")
                .replace("per-category thresholds", "per-cat.\\ $\\tau$")
                .replace("global threshold", "global $\\tau$")
                .replace("(trivial baseline)", "(trivial)"))


def _put(macros, prefix, name, t):
    for k in ("precision", "recall", "f1", "accuracy"):
        macros[_macro_name(prefix, name, k)] = _pct(t.get(k))
    macros[_macro_name(prefix, name, "auroc")] = _num(t.get("auroc"))
    ci = (t.get("ci95") or {})
    if ci.get("f1"):
        macros[_macro_name(prefix, name, "f1 lo")] = _pct(ci["f1"][0])
        macros[_macro_name(prefix, name, "f1 hi")] = _pct(ci["f1"][1])


def _bench_cuad(b, res, out, macros, made):
    rows = []
    for name, v in res.items():
        t = v["test"]
        th = v.get("thresholds", v.get("tau_tuned_on_dev"))
        th = "per cat." if isinstance(th, dict) else ("--" if isinstance(th, str) or _nan(th) else _num(th, 2))
        rows.append([_short(_tex(name)), th, _pct(t["precision"]), _pct(t["recall"]), _cell(t, "f1"),
                     _pct(t["accuracy"]), _cell(t, "auroc", False)])
    _table(out / "tables" / "tab_verifier.tex",
           f"Clause verifier against expert annotations on the CUAD test split ({b['n_test']} contracts $\\times$ "
           f"{len(b['categories'])} clause categories). Thresholds tuned on {b['n_dev']} held-out training contracts. "
           "Positive = clause present. F1 and AUROC with 95\\% bootstrap CI over contracts.",
           "tab:verifier", "lcccccc", ["Variant", "$\\tau$", "P (\\%)", "R (\\%)", "F1 (\\%)", "Acc.\\ (\\%)", "AUROC"],
           rows, size=r"\footnotesize")
    exp = b.get("expected_service_categories")
    if exp and all("test_expected_service_clauses" in v for v in res.values()):
        rows = []
        for name, v in res.items():
            t = v["test_expected_service_clauses"]
            rows.append([_short(_tex(name)), _pct(t["precision"]), _pct(t["recall"]), _cell(t, "f1"),
                         _pct(t["accuracy"]), _cell(t, "auroc", False)])
            _put(macros, "VerExp", name, t)
        _table(out / "tables" / "tab_verifier_expected.tex",
               f"Verifier on the {len(exp)} clauses of the service-agreement expected list ({_tex(', '.join(exp))}), "
               "CUAD test split. These are the clauses behind CCS for service agreements.",
               "tab:verifier-expected", "lccccc",
               ["Variant", "P (\\%)", "R (\\%)", "F1 (\\%)", "Acc.\\ (\\%)", "AUROC"], rows, size=r"\footnotesize")
        made.append("tab_verifier_expected")
    rec = (b.get("recommended") or {}).get("variant") or [k for k in res if not k.startswith("always")][-1]
    per = res[rec]["per_category"]
    rows = [[_tex(p["category"]), _pct(p["test_prevalence"]), _pct(p["precision"]), _pct(p["recall"]),
             _pct(p["f1"]), _num(p["auroc"])] for p in sorted(per, key=lambda p: -p["test_prevalence"])]
    _table(out / "tables" / "tab_verifier_percat.tex",
           f"Per-category verifier performance on the CUAD test split ({_tex(rec)}; the variant selected on dev data).",
           "tab:verifier-percat", "lccccc",
           ["Category", "Prev. (\\%)", "P (\\%)", "R (\\%)", "F1 (\\%)", "AUROC"], rows, size=r"\scriptsize")
    top = sorted(per, key=lambda p: -p["test_prevalence"])[:15]
    rep = rec.split(",")[0]
    pair = [n for n in (f"{rep}, global threshold", f"{rep}, per-category thresholds") if n in res] or list(res)[-2:]
    series = {}
    for n in pair:
        d = {p["category"]: p["f1"] for p in res[n]["per_category"]}
        series[n] = [None if _nan(d.get(p["category"])) else 100 * d[p["category"]] for p in top]
    fig_grouped([p["category"] for p in top], series, "F1 (%)", "", out / "figures" / "fig_verifier_percat.pdf")
    for name, v in res.items():
        _put(macros, "Ver", name, v["test"])
    macros["THVVerNTest"] = str(b["n_test"]); macros["THVVerNCats"] = str(len(b["categories"]))
    macros["THVVerNDev"] = str(b["n_dev"])
    macros["THVVerRecommended"] = _tex(rec)
    made += ["tab_verifier", "tab_verifier_percat", "fig_verifier_percat"]


def _bench_cnli(b, res, out, macros, made):
    rows = []
    for name, v in res.items():
        t = v["test"]
        c, ci = v.get("contradicted_accepted_as_supported"), v.get("contradicted_accepted_ci95")
        cc = "--" if c is None else (_pct(c) + (f" {{\\scriptsize[{_pct(ci[0])}, {_pct(ci[1])}]}}" if ci else ""))
        rows.append([_short(_tex(name)), _num(v.get("delta_tuned_on_dev"), 3), _pct(t["precision"]),
                     _pct(t["recall"]), _cell(t, "f1"), _cell(t, "auroc", False), cc])
        _put(macros, "Sup", name, t)
        macros[_macro_name("Sup", name, "contra")] = "--" if c is None else _pct(c)
        if ci:
            macros[_macro_name("Sup", name, "contra lo")] = _pct(ci[0])
            macros[_macro_name("Sup", name, "contra hi")] = _pct(ci[1])
    _table(out / "tables" / "tab_support.tex",
           f"Support scorer against ContractNLI labels on the test split ({b['n_test']} NDAs $\\times$ 17 hypotheses). "
           "Positive = hypothesis entailed by the contract; $\\delta$ tuned on the dev split. Last column: "
           "contradicted hypotheses wrongly accepted as supported. 95\\% bootstrap CIs over NDAs.",
           "tab:support", "lcccccc",
           ["Scorer", "$\\delta$", "P (\\%)", "R (\\%)", "F1 (\\%)", "AUROC", "Contra.\\ accepted (\\%)"],
           rows, size=r"\footnotesize")
    scorers = [n for n in res if res[n].get("alpha") is not None]
    comb = next((n for n in scorers if "combined" in n), scorers[-1])
    rows = [[_tex(p["topic"]), _pct(p["precision"]), _pct(p["recall"]), _pct(p["f1"]), _num(p["auroc"])]
            for p in res[comb]["per_hypothesis"]]
    _table(out / "tables" / "tab_support_perhyp.tex",
           f"Per-hypothesis support-scorer performance on the ContractNLI test split ({_tex(comb)}).",
           "tab:support-perhyp", "lcccc", ["Hypothesis topic", "P (\\%)", "R (\\%)", "F1 (\\%)", "AUROC"],
           rows, size=r"\scriptsize")
    fig_grouped(["Precision", "Recall", "F1"],
                {n: [None if _nan(res[n]["test"][k]) else 100 * res[n]["test"][k] for k in ("precision", "recall", "f1")]
                 for n in scorers}, "Score (%)", "", out / "figures" / "fig_support_alpha.pdf")
    names = [n for n in res if res[n].get("contradicted_accepted_as_supported") is not None]
    if names:
        mu = [100 * res[n]["contradicted_accepted_as_supported"] for n in names]
        lo = [100 * (res[n].get("contradicted_accepted_ci95") or [None, None])[0] if res[n].get("contradicted_accepted_ci95") else m
              for n, m in zip(names, [x / 100 for x in mu])]
        hi = [100 * (res[n].get("contradicted_accepted_ci95") or [None, None])[1] if res[n].get("contradicted_accepted_ci95") else m
              for n, m in zip(names, [x / 100 for x in mu])]
        fig_ci(names, {"Contradicted statements accepted as supported (%)": (mu, lo, hi)},
               out / "figures" / "fig_support_contra.pdf")
        made.append("fig_support_contra")
    macros["THVSupNTest"] = str(b["n_test"]); macros["THVSupNDev"] = str(b["n_dev"])
    made += ["tab_support", "tab_support_perhyp", "fig_support_alpha"]


# ---------------------------------------------------------------- builders
def build_assets(out_dir, prevalence=None, bench=None, results=None) -> dict:
    out = Path(out_dir); (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    macros = {}
    made = []
    not_results = False

    if prevalence:
        P = json.loads(Path(prevalence).read_text(encoding="utf-8"))
        th = P["threshold"]
        svc = [r for r in P["service_cuad"] if r["category"] != "Document Name"]
        rows = [[_tex(r["category"]), _pct(r["rate"]), "yes" if r["expected"] else ""] for r in svc]
        _table(out / "tables" / "tab_prevalence_service.tex",
               f"Clause prevalence in CUAD service-type contracts. Clauses present in at least {100 * th:.0f}\\% "
               "of contracts form the expected list for service agreements.",
               "tab:prev-service", "lrc", ["Clause category (CUAD)", "Present (\\%)", "Expected"], rows, size=r"\footnotesize")
        nda = P["nda_cnli"]
        rows = [[_tex(r["name"]), _pct(r["mentioned"]), _pct(r["entailed"]), "yes" if r["expected"] else ""] for r in nda]
        rows += [[_tex(r["category"]) + r"$^\dagger$", _pct(r["rate"]), "--", "yes" if r["expected"] else ""]
                 for r in P.get("nda_cuad_general", [])]
        _table(out / "tables" / "tab_prevalence_nda.tex",
               f"Obligation prevalence in ContractNLI NDAs (addressed = entailed or contradicted). "
               f"Topics addressed in at least {100 * th:.0f}\\% of NDAs form the expected list.",
               "tab:prev-nda", "lccc", ["Topic", "Addressed (\\%)", "Entailed (\\%)", "Expected"], rows,
               note=r"$^\dagger$General clause measured over all 510 CUAD contracts.", size=r"\footnotesize")
        fig_prevalence([{"label": r["category"], "rate": r["rate"], "expected": r["expected"]} for r in svc],
                       th, "Service agreements (CUAD)", out / "figures" / "fig_prevalence_service.pdf")
        fig_prevalence([{"label": r["name"], "rate": r["mentioned"], "expected": r["expected"]} for r in nda],
                       th, "NDAs (ContractNLI)", out / "figures" / "fig_prevalence_nda.pdf")
        macros.update({"THVThreshold": f"{100 * th:.0f}",
                       "THVNExpectedService": str(sum(r["expected"] for r in svc)),
                       "THVNExpectedNDA": str(sum(r["expected"] for r in nda) +
                                              sum(r["expected"] for r in P.get("nda_cuad_general", [])))})
        made += ["tab_prevalence_service", "tab_prevalence_nda", "fig_prevalence_service", "fig_prevalence_nda"]

    if bench:
        B = json.loads(Path(bench).read_text(encoding="utf-8"))
        if isinstance(B, list):
            B = {"meta": {"note": "", "not_results": False}, "benchmarks": B}
        not_results = bool(B["meta"].get("not_results"))
        for b in B["benchmarks"]:
            res = b["results"]
            if b["dataset"] == "CUAD":
                _bench_cuad(b, res, out, macros, made)
            elif b["dataset"] == "ContractNLI":
                _bench_cnli(b, res, out, macros, made)

    if results:
        R = json.loads(Path(results).read_text(encoding="utf-8"))
        t3 = R["tables"].get("Table 3 - Overall performance (mean, 95% bootstrap CI)", [])
        if t3:
            rows = []
            for r in t3:
                def cell(k):
                    lo, hi = r.get(k + "_ci", (None, None))
                    return "--" if _nan(r.get(k)) else f"{r[k]:.2f} [{lo:.2f}, {hi:.2f}]"
                rows.append([_tex(r["Method"]), str(r["n"]), cell("ccs"), cell("cci"), cell("hr")])
                for k in ("ccs", "cci", "hr"):
                    macros[_macro_name("Gen", r["Method"], k)] = "--" if _nan(r.get(k)) else f"{r[k]:.2f}"
            _table(out / "tables" / "tab_generation.tex",
                   "Generated drafts, measured automatically: mean [95\\% bootstrap CI]. CCS and CCI are computed by "
                   "the clause verifier against the data-derived expected list (its accuracy is in "
                   "Table~\\ref{tab:verifier}); HR is the share of statements unsupported by the requirements.",
                   "tab:generation", "lcccc", ["Method", "$n$", "CCS (\\%)", "CCI", "HR (\\%)"], rows,
                   size=r"\footnotesize")
            methods = [r["Method"] for r in t3]
            fig_ci(methods, {
                "CCS (%)": ([r["ccs"] for r in t3], [r["ccs_ci"][0] for r in t3], [r["ccs_ci"][1] for r in t3]),
                "HR (%)": ([r["hr"] for r in t3], [r["hr_ci"][0] for r in t3], [r["hr_ci"][1] for r in t3])},
                out / "figures" / "fig_generation.pdf")
            made += ["tab_generation", "fig_generation"]
        sig = R["tables"].get("Significance - paired bootstrap", [])
        sig = [s for s in sig if s["Metric"] in ("ccs", "hr")]
        if sig:
            rows = [[_tex(s["Comparison"]), s["Metric"].upper(), str(s["n"]), _num(s["Difference"], 2),
                     _num(s["p (Bonferroni, m=6)"], 4)] for s in sig]
            _table(out / "tables" / "tab_significance.tex",
                   "Paired bootstrap tests (10,000 resamples), Bonferroni-corrected.",
                   "tab:significance", "llccc", ["Comparison", "Metric", "$n$", "Difference", "$p$ (corr.)"], rows,
                   size=r"\footnotesize")
            made.append("tab_significance")
        macros["THVGenN"] = str(R.get("n_records", 0))
        c4 = R["tables"].get("Table 4 - Clause-level completeness (%)", [])
        if c4 and t3:
            ms = [r["Method"] for r in t3][:3]
            rows = [r for r in c4 if not r["Clause"].startswith(("All clauses", "Per-contract"))]
            _table(out / "tables" / "tab_generation_clauses.tex",
                   "Clause-level coverage of generated drafts (\\%), as measured by the verifier.",
                   "tab:generation-clauses", "l" + "c" * len(ms), ["Clause"] + [_tex(m) for m in ms],
                   [[_tex(r["Clause"])] + [_num(r.get(m), 1) for m in ms] for r in rows], size=r"\scriptsize")
            made.append("tab_generation_clauses")

    lines = ["% Generated by `thv paper-assets`. Do not edit by hand.",
             r"\newif\ifTHVnotresults", r"\THVnotresults" + ("true" if not_results else "false")]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (out / "macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "MACROS.txt").write_text("\n".join(f"\\{k} = {v}" for k, v in sorted(macros.items())) + "\n",
                                    encoding="utf-8")
    return {"made": made, "macros": macros, "not_results": not_results}
