"""Route 1 (public lawyer-annotated data) on tiny synthetic files in the real formats."""
import json
import zipfile

from conftest import FULL
from thv import ClauseRepository, Method, Store, THVConfig, THVRunner
from thv.bench import auroc, bench_support, bench_verifier, best_threshold
from thv.datasets import load_contractnli, load_cuad
from thv.derive import derive_repository, write_repository
from thv.evaluate import evaluate
from thv.llm import EchoLLM
from thv.models import HashingEncoder, LexicalNLI

CATS = ["Document Name", "Parties", "Governing Law", "Cap On Liability", "Insurance"]
GL = "This Agreement shall be governed by the laws of the State of New York."
CAP = "In no event shall either party's aggregate liability exceed the fees paid in the prior twelve months."
INS = "Provider shall maintain commercial general liability insurance of not less than one million dollars."


def _contract(i, kind, with_cap, with_ins):
    body = [f"SERVICES AGREEMENT between Alpha Corp and Beta LLC number {i}.", GL]
    if with_cap: body.append(CAP)
    if with_ins: body.append(INS)
    text = "\n\n".join(body)
    qas = []
    for c in CATS:
        ans = []
        if c == "Parties": ans = [{"text": "Alpha Corp", "answer_start": text.index("Alpha Corp")}]
        if c == "Governing Law": ans = [{"text": GL, "answer_start": text.index(GL)}]
        if c == "Cap On Liability" and with_cap: ans = [{"text": CAP, "answer_start": text.index(CAP)}]
        if c == "Insurance" and with_ins: ans = [{"text": INS, "answer_start": text.index(INS)}]
        qas.append({"id": f"{i}__{c}", "question": f'Highlight the parts (if any) of this contract related to "{c}" that should be reviewed by a lawyer.',
                    "answers": ans, "is_impossible": not ans})
    return {"title": f"CO{i}_EX-10.{i}_{kind}", "paragraphs": [{"context": text, "qas": qas}]}


def make_cuad(tmp):
    data = [_contract(i, "SERVICES AGREEMENT" if i % 2 else "SUPPLY AGREEMENT", i % 3 != 0, i % 4 == 0)
            for i in range(120)]
    z = tmp / "data.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("CUADv1.json", json.dumps({"data": data}))
        f.writestr("test.json", json.dumps({"data": data[:30]}))
    return z


HYP = {"nda-4": {"short_description": "Limited use", "hypothesis": "The Receiving Party shall not use Confidential Information for any purpose other than the Purpose."},
       "nda-11": {"short_description": "No reverse engineering", "hypothesis": "The Receiving Party shall not reverse engineer any objects which embody Confidential Information."}}


def make_cnli(tmp):
    d = tmp / "cnli"; d.mkdir()
    for split, n in (("train", 30), ("dev", 12), ("test", 12)):
        docs = []
        for i in range(n):
            spans_txt = ["MUTUAL NON-DISCLOSURE AGREEMENT between the parties.",
                         "The Receiving Party shall use Confidential Information solely for the Purpose and for no other purpose."]
            ann = {"nda-4": {"choice": "Entailment", "spans": [1]}, "nda-11": {"choice": "NotMentioned", "spans": []}}
            if i % 2:
                spans_txt.append("The Receiving Party shall not reverse engineer, decompile or disassemble any objects embodying Confidential Information.")
                ann["nda-11"] = {"choice": "Entailment", "spans": [2]}
            text, spans, pos = "", [], 0
            for t in spans_txt:
                spans.append([pos, pos + len(t)]); text += t + "\n"; pos = len(text)
            docs.append({"id": hash((split, i)) % 10**6, "file_name": f"{split}{i}.pdf", "text": text,
                         "document_type": "search-pdf", "url": "", "spans": spans,
                         "annotation_sets": [{"annotations": ann}]})
        (d / f"{split}.json").write_text(json.dumps({"documents": docs, "labels": HYP}))
    return d


def test_loaders_and_derivation(tmp_path):
    cz, cn = make_cuad(tmp_path), make_cnli(tmp_path)
    cuad = load_cuad(cz)
    assert len(cuad) == 120 and sum(c.split == "test" for c in cuad) == 30
    assert sum(c.is_service for c in cuad) == 60
    docs, hyps = load_contractnli(cn)
    assert len(docs) == 54 and set(hyps) == set(HYP)
    data, rep = derive_repository(cz, cn, threshold=0.5, nda_general=True)
    svc = data["requirements"]["Service Agreement"]["US"]["expected"]
    assert "governing_law" in svc and "cap_on_liability" in svc and "insurance" not in svc
    nda = data["requirements"]["NDA"]["US"]["expected"]
    assert "nda_limited_use" in nda and "nda_no_reverse_engineering" in nda   # 100% and 50%
    assert data["provenance"]["datasets"]["CUAD"]["sha256"]
    assert all(e for e in data["categories"]["governing_law"]["exemplars"])
    write_repository(data, tmp_path / "repo.yaml")
    repo = ClauseRepository.load(tmp_path / "repo.yaml")
    m = repo.mandatory("Service Agreement", "US")
    assert {x.id for x in m} == set(svc) and all(x.tier == "expected" for x in m)
    assert m[0].exemplars


def test_benchmarks_run(tmp_path):
    cz, cn = make_cuad(tmp_path), make_cnli(tmp_path)
    v = bench_verifier(cz, HashingEncoder(), n_dev=30, log=lambda *a: None)
    ex = v["results"]["description + exemplars, global threshold"]["test"]
    assert ex["n"] == ex["tp"] + ex["fp"] + ex["fn"] + ex["tn"] and ex["f1"] > 0.7
    assert ex["ci95"]["f1"][0] <= ex["f1"] <= ex["ci95"]["f1"][1]
    base = v["results"]["always present (trivial baseline)"]["test"]
    assert base["recall"] == 1.0 and base["fn"] == 0
    assert set(v["results"]) >= {"description only, per-category thresholds", "description + exemplars, per-category thresholds"}
    assert v["recommended"]["per_category_tau"] and "test_expected_service_clauses" in v["results"]["description only, global threshold"]
    s = bench_support(cn, HashingEncoder(), LexicalNLI(), log=lambda *a: None)
    comb = s["results"]["combined (alpha=0.5)"]["test"]
    assert comb["auroc"] > 0.8
    assert s["results"]["always supported (trivial baseline)"]["contradicted_accepted_as_supported"] in (None, 1.0)
    assert abs(auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-9
    assert best_threshold([0.1, 0.9, 0.8], [0, 1, 1])[1] == 1.0


def test_automatic_only_evaluation(tmp_path):
    cz, cn = make_cuad(tmp_path), make_cnli(tmp_path)
    data, _ = derive_repository(cz, cn)
    write_repository(data, tmp_path / "repo.yaml")
    repo = ClauseRepository.load(tmp_path / "repo.yaml")
    st = Store(tmp_path / "r.db")
    st.add_case("s1", "Service Agreement", "US", "Cloud migration services for 12 months.", "test")
    cfg = THVConfig(tau=0.35, delta=0.35, template_tau=0.6)
    r = THVRunner(st, repo, HashingEncoder(), LexicalNLI(), cfg)
    r.register(Method("THV", "thv", EchoLLM(FULL + "\n" + CAP), True, cfg))
    r.register(Method("Direct", "direct", EchoLLM(FULL), False, cfg))
    r.generate("s1", "THV"); r.generate("s1", "Direct")
    res = evaluate(st, cfg, tmp_path / "out", reference="THV", require_review=False)
    t3 = {x["Method"]: x for x in res["tables"]["Table 3 - Overall performance (mean, 95% bootstrap CI)"]}
    assert t3["THV"]["n"] == 1 and t3["THV"]["ccs"] >= t3["Direct"]["ccs"]
    assert evaluate(st, cfg, tmp_path / "out2", require_review=True)["n_records"] == 0


def test_paper_assets_and_template(tmp_path):
    import shutil, subprocess
    from pathlib import Path
    from thv.assets import build_assets
    from thv.bench import report
    from thv.derive import report_markdown
    cz, cn = make_cuad(tmp_path), make_cnli(tmp_path)
    data, rep = derive_repository(cz, cn)
    (tmp_path / "prev.json").write_text(json.dumps({"threshold": 0.5, **rep}))
    v = bench_verifier(cz, HashingEncoder(), n_dev=30, log=lambda *a: None)
    s = bench_support(cn, HashingEncoder(), LexicalNLI(), log=lambda *a: None)
    report([v, s], tmp_path / "bench", note="LIGHTWEIGHT STAND-IN MODELS: pipeline check only")
    res = build_assets(tmp_path / "paper" / "generated", tmp_path / "prev.json",
                       tmp_path / "bench" / "bench_results.json")
    assert res["not_results"] is True
    for name in ("tab_prevalence_service", "tab_verifier", "tab_support"):
        assert (tmp_path / "paper" / "generated" / "tables" / f"{name}.tex").exists()
    for name in ("fig_prevalence_nda", "fig_verifier_percat", "fig_support_alpha"):
        assert (tmp_path / "paper" / "generated" / "figures" / f"{name}.pdf").exists()
    macros = (tmp_path / "paper" / "generated" / "macros.tex").read_text()
    assert r"\THVnotresultstrue" in macros
    assert "THVVerDescriptionOnlyPerCategoryThresholdsFone" in macros and "THVVerAlwaysPresentTrivialBaselineFone" in macros
    assert "THVSupCombinedAlphaFone" in macros and "THVSupCombinedAlphaContra" in macros
    assert (tmp_path / "paper" / "generated" / "tables" / "tab_verifier_expected.tex").exists()
    assert (tmp_path / "bench" / "thresholds.json").exists()
    tpl = Path(__file__).parents[1] / "thv" / "paper_template"
    for f in tpl.iterdir():
        shutil.copy(f, tmp_path / "paper" / f.name)
    if shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd=tmp_path / "paper",
                           capture_output=True, timeout=180)
        log = (tmp_path / "paper" / "main.log").read_text(errors="ignore")
        assert (tmp_path / "paper" / "main.pdf").exists() and "\n! " not in log


def test_reverify_with_tuned_thresholds(tmp_path):
    from thv.config import THVConfig
    from thv.reverify import reverify
    cz, cn = make_cuad(tmp_path), make_cnli(tmp_path)
    data, _ = derive_repository(cz, cn)
    write_repository(data, tmp_path / "repo.yaml")
    repo = ClauseRepository.load(tmp_path / "repo.yaml")
    st = Store(tmp_path / "r.db")
    st.add_case("s1", "Service Agreement", "US", "Cloud migration services for 12 months.", "test")
    cfg = THVConfig(tau=0.99, delta=0.35, template_tau=0.6)          # far too strict on purpose
    r = THVRunner(st, repo, HashingEncoder(), LexicalNLI(), cfg)
    r.register(Method("THV", "thv", EchoLLM(FULL + "\n" + CAP), True, cfg))
    did = r.generate("s1", "THV")
    before = st.draft(did)["verification"]["ccs"]
    thr = {"verifier": {"variant": "description only, per-category thresholds", "use_exemplars": False,
                        "global_tau": 0.2, "per_category_tau": {"governing_law": 0.1}},
           "support": {"combined (alpha=0.5)": {"alpha": 0.5, "delta": 0.3}}}
    (tmp_path / "thresholds.json").write_text(json.dumps(thr))
    cfg2 = THVConfig(template_tau=0.6)
    used = cfg2.apply_thresholds(tmp_path / "thresholds.json")
    assert used["verifier"].startswith("description only") and cfg2.tau_per_category["governing_law"] == 0.1
    res = reverify(st, repo, HashingEncoder(), LexicalNLI(), cfg2, tmp_path / "thresholds.json", log=lambda *a: None)
    d = st.draft(did)
    assert res["drafts"] == 1 and d["verification"]["ccs"] > before
    assert d["verification_orig"]["ccs"] == before                  # original kept
    assert d["params"]["reverified"]["use_exemplars"] is False
    reverify(st, repo, HashingEncoder(), LexicalNLI(), cfg2, tmp_path / "thresholds.json", log=lambda *a: None)
    assert st.draft(did)["verification_orig"]["ccs"] == before      # not overwritten on re-run


def test_disk_cache_matches(tmp_path):
    import numpy as np
    from thv.cache import cached_models
    enc, nli = cached_models(HashingEncoder(), LexicalNLI(), tmp_path / "c.sqlite")
    a = enc.encode(["governing law clause", "parties"])
    enc2, nli2 = cached_models(HashingEncoder(), LexicalNLI(), tmp_path / "c.sqlite")
    assert np.allclose(a, enc2.encode(["governing law clause", "parties"]))
    p = nli.entail_prob(["the sky is blue today"], ["the sky is blue"])
    assert np.allclose(p, nli2.entail_prob(["the sky is blue today"], ["the sky is blue"]))
