"""Command-line entry point.

  thv init-cases   --out cases.jsonl [--per-cell 250 --dev-per-cell 17]
  thv load-cases   --db runs.db --cases cases.jsonl
  thv generate     --db runs.db --method THV --kind thv --llm vllm:meta-llama/Meta-Llama-3-8B-Instruct@http://localhost:8000/v1
  thv review       --db runs.db  [--port 5000]
  thv evaluate     --db runs.db --out results/ --reference THV
  thv sweep-tau    --db runs.db --method THV
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import load_cases, scenario_cases, write_jsonl
from .clauses import ClauseRepository
from .config import THVConfig
from .evaluate import evaluate
from .llm import make_llm
from .models import load_models
from .pipeline import Method, THVRunner
from .store import Store
from .verify import sweep_tau


def _runner(a, cfg):
    enc, nli = load_models(cfg, lightweight=getattr(a, "lightweight", False))
    return THVRunner(Store(a.db), ClauseRepository.load(a.repo), enc, nli, cfg)


def main(argv=None):
    p = argparse.ArgumentParser(prog="thv")
    p.add_argument("--config", help="YAML/JSON overrides for THVConfig")
    p.add_argument("--repo", help="clause repository YAML (default: bundled starter)")
    p.add_argument("--lightweight", action="store_true",
                   help="test encoder/NLI stand-ins instead of SBERT + DeBERTa (NOT for reported results)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init-cases"); s.add_argument("--out", required=True)
    s.add_argument("--per-cell", type=int, default=250); s.add_argument("--dev-per-cell", type=int, default=17)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--jurisdictions", nargs="+", default=["IN", "US", "UK", "EU"])
    s.add_argument("--types", nargs="+", default=["NDA", "Service Agreement"])

    s = sub.add_parser("load-cases"); s.add_argument("--db", required=True); s.add_argument("--cases", required=True)

    s = sub.add_parser("generate"); s.add_argument("--db", required=True)
    s.add_argument("--method", required=True, help="label, e.g. THV, 'GPT-4 Direct', RAG, 'THV -Verification'")
    s.add_argument("--kind", choices=["thv", "direct", "rag"], required=True)
    s.add_argument("--llm", required=True, help="openai:gpt-4-turbo | vllm:MODEL@URL | ollama:MODEL | hf:MODEL")
    s.add_argument("--show-reports", action="store_true",
                   help="show V and H to reviewers (always on for THV; use for the matched-interface condition)")
    s.add_argument("--split", default=None); s.add_argument("--limit", type=int)
    s.add_argument("--thresholds", default=None, help="bench/thresholds.json: use tuned thresholds for new drafts")
    s.add_argument("--timeout", type=float, default=1800, help="seconds to wait for one draft (default 1800)")
    s.add_argument("--max-tokens", type=int, default=None, help="cap on draft length in tokens (default 4096)")
    s.add_argument("--retries", type=int, default=2, help="retries per case after a timeout or connection error")
    s.add_argument("--support-variant", default="combined (alpha=0.5)")
    s.add_argument("--ablate", nargs="*", default=[],
                   choices=["structured_prompt", "verification", "hallucination", "hitl_loop"])

    s = sub.add_parser("review"); s.add_argument("--db", required=True)
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=5000)
    s.add_argument("--methods-from", help="JSON file describing methods for the refinement loop")

    s = sub.add_parser("evaluate"); s.add_argument("--db", required=True); s.add_argument("--out", required=True)
    s.add_argument("--reference", default="THV"); s.add_argument("--split", default="test")
    s.add_argument("--no-review", action="store_true",
                   help="automatic-only study: include drafts without expert review (CCS, CCI, HR only)")

    s = sub.add_parser("derive-clauses", help="build the clause repository from CUAD + ContractNLI")
    s.add_argument("--cuad", required=True, help="CUAD repo folder or its data.zip")
    s.add_argument("--contractnli", required=True, help="contract-nli.zip or its extracted folder")
    s.add_argument("--threshold", type=float, default=0.5)
    s.add_argument("--exemplars", type=int, default=8)
    s.add_argument("--no-nda-general", action="store_true",
                   help="do not add general CUAD clauses (parties, governing law, ...) to the NDA list")
    s.add_argument("--jurisdictions", nargs="+", default=["US", "UK", "IN"])
    s.add_argument("--out", default=None, help="YAML to write (default: thv/data/clause_repository.yaml)")

    s = sub.add_parser("bench", help="score the verifier (CUAD) and support scorer (ContractNLI) against lawyer labels")
    s.add_argument("--cuad"); s.add_argument("--contractnli")
    s.add_argument("--out", default="bench")
    s.add_argument("--limit", type=int, help="only the first N documents per split (quick check)")
    s.add_argument("--no-cache", action="store_true", help="do not store embeddings / NLI results on disk")

    s = sub.add_parser("sweep-tau"); s.add_argument("--db", required=True); s.add_argument("--method", required=True)
    s.add_argument("--split", default="dev")

    s = sub.add_parser("export-clause-review", help="Excel form for the lawyer to check the clause list")
    s.add_argument("--out", default="Clause_Review_Form.xlsx")
    s.add_argument("--jurisdictions", nargs="+", default=None)

    s = sub.add_parser("import-clause-review", help="apply the lawyer's filled form to the clause list")
    s.add_argument("--form", required=True)
    s.add_argument("--out", default=None, help="YAML to write (default: the active repository)")

    s = sub.add_parser("export-validation", help="two-tier clause validation form for the lawyer")
    s.add_argument("--out", default="THV_Clause_Validation.xlsx")
    s.add_argument("--draft", default=None, help="draft v2 YAML (default: bundled AI-assisted draft)")

    s = sub.add_parser("import-validation", help="apply the lawyer's signed validation form")
    s.add_argument("--form", required=True)
    s.add_argument("--draft", default=None)
    s.add_argument("--out", default=None, help="YAML to write (default: thv/data/clause_repository.yaml)")

    s = sub.add_parser("reverify", help="re-score stored drafts with thresholds tuned by thv bench (no LLM calls)")
    s.add_argument("--db", required=True)
    s.add_argument("--thresholds", required=True, help="bench/thresholds.json")
    s.add_argument("--support-variant", default="combined (alpha=0.5)")
    s.add_argument("--no-hallucination", action="store_true", help="re-score clauses only (faster)")

    s = sub.add_parser("paper-assets", help="LaTeX tables, figures and number macros from measured outputs")
    s.add_argument("--prevalence", default=None,
                   help="clause_repository_prevalence.json (default: the bundled one)")
    s.add_argument("--bench", default=None, help="bench/bench_results.json")
    s.add_argument("--results", default=None, help="results/results.json from thv evaluate")
    s.add_argument("--out", default="paper/generated")

    s = sub.add_parser("paper-template", help="copy the fresh paper template (LaTeX) to a folder")
    s.add_argument("--out", default="paper")

    a = p.parse_args(argv)
    if a.cmd == "reverify":
        cfg = THVConfig.load(a.config)
        from .cache import cached_models
        from .reverify import reverify
        used = cfg.apply_thresholds(a.thresholds, a.support_variant)
        print("thresholds:", used)
        enc, nli = load_models(cfg, a.lightweight)
        enc, nli = cached_models(enc, nli, Path(a.db).with_suffix(".cache.sqlite"))
        st = Store(a.db)
        repo = ClauseRepository.load(a.repo)
        res = reverify(st, repo, enc, nli, cfg, a.thresholds, not a.no_hallucination)
        print(f"re-scored {res['drafts']} drafts ({res['ccs_changed']} CCS values changed); "
              f"original scores kept in verification_orig / hallucination_orig")
        return
    if a.cmd == "paper-assets":
        from .assets import build_assets
        prev = a.prevalence or str(Path(__file__).parent / "data" / "clause_repository_prevalence.json")
        res = build_assets(a.out, prev, a.bench, a.results)
        print(f"{len(res['made'])} assets -> {a.out}: " + ", ".join(res["made"]))
        print(f"{len(res['macros'])} number macros -> {a.out}/macros.tex (list in MACROS.txt)")
        if res["not_results"]:
            print("WARNING: the benchmark was run with stand-in models or --limit. "
                  "The paper will show a 'not results' banner.")
        return
    if a.cmd == "paper-template":
        import shutil
        src = Path(__file__).parent / "paper_template"
        dst = Path(a.out); dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and not (dst / f.name).exists():
                shutil.copy(f, dst / f.name)
                print(f"copied {f.name}")
            elif f.is_file():
                print(f"kept your existing {f.name}")
        return
    if a.cmd == "export-validation":
        from .validation import export_validation
        print(f"wrote {export_validation(a.out, a.draft)}")
        return
    if a.cmd == "import-validation":
        from .validation import import_validation
        try:
            res = import_validation(a.form, a.draft, a.out)
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"validated repository written to {res['written']}")
        print("reviewer: " + ", ".join(f"{k}: {v}" for k, v in res["reviewer"].items()
                                       if v and not k.startswith("Declaration")))
        print(f"{len(res['changes'])} change(s) from the draft:")
        for ch in res["changes"]:
            print("  - " + ch)
        return
    if a.cmd == "export-clause-review":
        from .clause_review import export_review
        print(f"wrote {export_review(a.out, a.repo, a.jurisdictions)}")
        return
    if a.cmd == "import-clause-review":
        from .clause_review import import_review
        res = import_review(a.form, a.repo, a.out)
        print(f"updated {res['written']}")
        print("reviewer: " + ", ".join(f"{k}: {v}" for k, v in res["reviewer"].items() if v))
        print(f"{len(res['changes'])} change(s):")
        for ch in res["changes"]:
            print("  - " + ch)
        return
    cfg = THVConfig.load(a.config)

    if a.cmd == "init-cases":
        cases = scenario_cases(a.per_cell, jurisdictions=a.jurisdictions,
                               dev_per_cell=a.dev_per_cell, seed=a.seed)
        cases = [c for c in cases if c["contract_type"] in a.types]
        write_jsonl(cases, a.out)
        print(f"wrote {len(cases)} cases to {a.out}")
    elif a.cmd == "load-cases":
        st = Store(a.db)
        cases = load_cases(a.cases)
        for c in cases:
            st.add_case(c["case_id"], c["contract_type"], c["jurisdiction"], c["requirements"],
                        c.get("split", "test"), c.get("meta"))
        print(f"loaded {len(cases)} cases into {a.db}")
    elif a.cmd == "generate":
        if a.thresholds:
            print("using tuned thresholds:", cfg.apply_thresholds(a.thresholds, a.support_variant))
        for ab in a.ablate:
            setattr(cfg, f"use_{ab}", False)
        if a.max_tokens:
            cfg.max_tokens = a.max_tokens
        r = _runner(a, cfg)
        show = a.show_reports or a.kind == "thv"
        r.register(Method(a.method, a.kind, make_llm(a.llm), show_reports=show, cfg=cfg))
        _save_method(a.db, a.method, a.kind, a.llm, show, cfg)
        done = {d["case_id"] for d in r.store.drafts(method=a.method)}
        allc = r.store.cases(a.split)
        todo = [c for c in allc if c["contract_type"] in r.repo.contract_types]
        if len(todo) < len(allc):
            print(f"skipping {len(allc) - len(todo)} case(s) whose contract type is not in the clause repository")
        todo = [c for c in todo if c["case_id"] not in done][: a.limit]
        import os, time as _t
        os.environ["THV_LLM_TIMEOUT"] = str(a.timeout)
        if hasattr(r.methods[a.method].llm, "timeout"):
            r.methods[a.method].llm.timeout = a.timeout
        failed = []
        t_start = _t.time()
        for i, c in enumerate(todo, 1):
            for attempt in range(a.retries + 1):
                try:
                    t0 = _t.time()
                    did = r.generate(c["case_id"], a.method)
                    took = _t.time() - t0
                    eta = (_t.time() - t_start) / i * (len(todo) - i) / 3600
                    print(f"[{i}/{len(todo)}] {c['case_id']} -> draft {did}  ({took / 60:.1f} min; "
                          f"about {eta:.1f} h left for this method)", flush=True)
                    break
                except (OSError, TimeoutError) as e:          # URLError, timeouts, refused connections
                    print(f"[{i}/{len(todo)}] {c['case_id']}: attempt {attempt + 1} failed ({type(e).__name__}: "
                          f"{str(e)[:120]})", flush=True)
                    if "refused" in str(e).lower():
                        raise SystemExit("[PROBLEM] Cannot reach the LLM server. Is Ollama running? "
                                         "Start it from the Start menu, then run the same command again.")
            else:
                failed.append(c["case_id"])
                print(f"[{i}/{len(todo)}] {c['case_id']}: skipped after {a.retries + 1} attempts "
                      f"(it will be tried again the next time you run this command)", flush=True)
        if failed:
            print(f"WARNING: {len(failed)} case(s) failed and were skipped: {', '.join(failed[:10])}"
                  f"{' ...' if len(failed) > 10 else ''}. Run the same command again to retry them.")
            if len(failed) == len(todo):
                raise SystemExit(1)
    elif a.cmd == "review":
        from .review_app import create_app
        r = _runner(a, cfg)
        for m in _load_methods(a.db):
            mcfg = THVConfig.from_dict(m["cfg"])
            r.register(Method(m["name"], m["kind"], make_llm(m["llm"]), m["show_reports"], mcfg))
        create_app(r).run(host=a.host, port=a.port)
    elif a.cmd == "derive-clauses":
        from .clauses import DEFAULT_REPO
        from .derive import derive_repository, report_markdown, write_repository
        import shutil
        data, rep = derive_repository(a.cuad, a.contractnli, a.threshold, a.exemplars,
                                      not a.no_nda_general, tuple(a.jurisdictions), cfg.seed)
        dst = Path(a.out) if a.out else DEFAULT_REPO
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.copy(dst, dst.with_suffix(".yaml.bak"))
        write_repository(data, dst)
        rp = dst.with_name(dst.stem + "_prevalence.md")
        rp.write_text(report_markdown(rep, a.threshold), encoding="utf-8")
        dst.with_name(dst.stem + "_prevalence.json").write_text(
            json.dumps({"threshold": a.threshold, **rep}, indent=2), encoding="utf-8")
        for ct, v in data["requirements"].items():
            first = next(iter(v.values()))["expected"]
            print(f"{ct}: {len(first)} expected clauses")
        print(f"repository -> {dst}\nprevalence table -> {rp}")
    elif a.cmd == "bench":
        from .bench import bench_support, bench_verifier, report
        if not (a.cuad or a.contractnli):
            raise SystemExit("give --cuad and/or --contractnli")
        enc, nli = load_models(cfg, a.lightweight)
        if not a.no_cache:
            from .cache import cached_models
            cache_path = Path(a.out) / "cache.sqlite"
            enc, nli = cached_models(enc, nli, cache_path)
            print(f"cache: {cache_path} (re-runs with the same models reuse it)")
        res = []
        if a.cuad:
            res.append(bench_verifier(a.cuad, enc, limit=a.limit))
        if a.contractnli:
            res.append(bench_support(a.contractnli, enc, nli, cfg.nli_top_k or 5, limit=a.limit))
        note = ("LIGHTWEIGHT STAND-IN MODELS: pipeline check only, not results." if a.lightweight
                else f"Models: {cfg.encoder_name}; {cfg.nli_name}.")
        if a.limit:
            note += f" Limited to {a.limit} documents per split: not full results."
        print(f"report -> {report(res, a.out, note)}")
    elif a.cmd == "evaluate":
        res = evaluate(Store(a.db), cfg, a.out, a.reference, None if a.split == "all" else a.split,
                       require_review=not a.no_review)
        print(f"{res['n_records']} completed cases -> {a.out}/report.md")
    elif a.cmd == "sweep-tau":
        st = Store(a.db)
        enc, _ = load_models(cfg, a.lightweight)
        repo = ClauseRepository.load(a.repo)
        texts, msets, gold = [], [], []
        for d in st.drafts(method=a.method):
            c = st.case(d["case_id"])
            if c["split"] != a.split:
                continue
            rv = next(iter(st.reviews(d["draft_id"])), None)
            if rv and rv["gt_presence"]:
                texts.append(d["output"]); gold.append(rv["gt_presence"])
                msets.append(repo.mandatory(c["contract_type"], c["jurisdiction"]))
        rows = sweep_tau(texts, msets, gold, enc)
        best = max(rows, key=lambda r: r["f1"]) if rows else None
        print(json.dumps({"rows": rows, "best": best}, indent=2))


def _save_method(db, name, kind, llm, show, cfg):
    st = Store(db)
    st.db.execute("CREATE TABLE IF NOT EXISTS methods (name TEXT PRIMARY KEY, spec TEXT)")
    st.db.execute("INSERT OR REPLACE INTO methods VALUES (?,?)",
                  (name, json.dumps({"name": name, "kind": kind, "llm": llm,
                                     "show_reports": show, "cfg": cfg.to_dict()})))
    st.db.commit()


def _load_methods(db):
    st = Store(db)
    st.db.execute("CREATE TABLE IF NOT EXISTS methods (name TEXT PRIMARY KEY, spec TEXT)")
    return [json.loads(r[0]) for r in st.db.execute("SELECT spec FROM methods")]


if __name__ == "__main__":
    main()
