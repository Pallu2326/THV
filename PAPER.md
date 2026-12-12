# From experiments to a fresh paper

```
 datasets ──► thv bench ───────────► bench/bench_results.json ──┐
 (CUAD,       (verifier, support                                │
 ContractNLI)  scorer vs lawyer labels)                         ├─► thv paper-assets ──► paper/generated/
                                                                │      tables/*.tex  (13 tables)
 cases ──► thv generate ──► thv evaluate --no-review ──────────┘      figures/*.pdf (6 figures)
           (THV + baselines)  results/results.json                    macros.tex    (every number)
                                                                               │
                                     paper/main.tex (fresh template) ◄─────────┘
```

## 1. Run everything

The one-click option on Windows is `run_study.bat`. Edit `LLM` and `PER_CELL` at the
top first. The manual commands are in `ROUTE1.md`.

| Step | Time on a laptop CPU | Output |
|---|---|---|
| `thv bench` | 3–4 h the first time; minutes after that (results are cached in `bench/cache.sqlite`) | `bench/bench_results.json`, `bench/bench_report.md`, `bench/thresholds.json` |
| `thv generate` × 3 methods, 100 cases | overnight with Ollama; much faster on a GPU or with a Groq key | `route1.db` |
| `thv reverify` | 10–40 min | re-scores every stored draft with the thresholds tuned on dev data; no LLM calls |
| `thv evaluate --no-review` | 1 min | `results/results.json`, `results/report.md` |
| `thv paper-assets` | 1 min | `paper/generated/` |

## 2. What you get

| Paper element | File | Source |
|---|---|---|
| Table: service-agreement clause prevalence | `tab_prevalence_service.tex` | CUAD |
| Table: NDA obligation prevalence | `tab_prevalence_nda.tex` | ContractNLI |
| Figure: prevalence bars, ×2 | `fig_prevalence_service.pdf`, `fig_prevalence_nda.pdf` | same |
| Table: verifier vs lawyer labels, 4 variants + trivial baseline, with 95% CIs | `tab_verifier.tex` | CUAD test split |
| Table: verifier on the clauses behind CCS | `tab_verifier_expected.tex` | CUAD test split |
| Table + figure: per-category verifier F1 | `tab_verifier_percat.tex`, `fig_verifier_percat.pdf` | same |
| Table + figure: support scorer, α ablation + trivial baseline, with CIs | `tab_support.tex`, `fig_support_alpha.pdf` | ContractNLI test split |
| Figure: contradicted statements accepted as supported | `fig_support_contra.pdf` | ContractNLI test split |
| Table: per-hypothesis support scorer | `tab_support_perhyp.tex` | same |
| Table + figure: generated drafts (CCS, CCI, HR with 95% CI) | `tab_generation.tex`, `fig_generation.pdf` | your drafts |
| Table: significance tests | `tab_significance.tex` | your drafts |
| Table: per-clause coverage of drafts | `tab_generation_clauses.tex` | your drafts |
| Every number used in the text | `macros.tex` (readable list in `MACROS.txt`) | all of the above |

Figures use a colour-blind-safe palette with hatching, so they also read in grayscale
print.

## 3. Writing the paper

1. Upload the whole `paper` folder to Overleaf (or open `main.tex` in TeXstudio).
2. The template is a complete fresh paper:
   - title, abstract, introduction, related work, method, setup, results,
     limitations, declarations and 29 references;
   - CUAD, ContractNLI, SBERT, DeBERTaV3 and Llama 3 citations are added.
3. Numbers in the text are written as `\val{THVVerDescriptionExemplarsFone}`. They
   fill in automatically from `macros.tex`, so text and tables can never disagree.
4. A red `[name?]` means that number doesn't exist yet. For example, a method you
   didn't run, or a different method name. Use the method names `THV`,
   `Llama-3 Direct` and `THV -StructuredPrompt`, or rename the macros.
5. Red `[TODO: ...]` marks are where you write interpretation. Base every sentence
   on a table. Interpret only differences that are significant in
   `tab_significance`.
6. If the benchmark was run with `--lightweight` or `--limit`, a red banner says the
   numbers are **not results**. It disappears only after a full run with the real
   models.

When results change, re-run `thv paper-assets` and recompile. Don't edit the files in
`generated/` by hand.

## 4. Before submitting

- [ ] Full `thv bench` run with the real models (no banner).
- [ ] Threshold sensitivity: run `thv derive-clauses --threshold 0.4` and `0.6`, and
      report how the lists change.
- [ ] All `[TODO]` and `[name?]` marks resolved.
- [ ] Add 3–5 recent related-work citations, each checked on the publisher's site.
- [ ] Code and outputs deposited (GitHub + Zenodo DOI); fill in Data and Code
      Availability.
- [ ] AI-use declaration written according to the journal's policy.
- [ ] Co-authors have read the final version.
