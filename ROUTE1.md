# Route 1: evaluation without a lawyer, using lawyer-annotated public data

No reviewer is needed. Every number comes from either:

- expert labels in two public datasets, or
- automatic measurement of drafts that THV and the baselines generate.

The paper can no longer claim expert approval, so EAR, LVS, HAR and HRE are dropped.

| Source | What it is | Used for |
|---|---|---|
| **CUAD** (Hendrycks et al., NeurIPS 2021, CC BY 4.0) | 510 commercial contracts from SEC filings, 41 clause categories labelled by legal experts | Service-agreement clause list; clause-verifier accuracy |
| **ContractNLI** (Koreeda & Manning, Findings of EMNLP 2021, CC BY 4.0) | 607 NDAs, 17 obligations each labelled Entailment / Contradiction / NotMentioned | NDA clause list; accuracy of the hallucination support scorer |

## What is already done

`thv/data/clause_repository.yaml` was built with `thv derive-clauses` from both
datasets, using the rule "a clause is expected if it appears in at least 50% of real
contracts of that type".

- **NDA:** 17 clauses: 11 ContractNLI obligations and 6 general clauses from CUAD.
- **Service agreement:** 8 clauses from CUAD service-type contracts.

Each clause carries up to 8 real annotated clause texts from the **train** splits,
which the verifier matches against. The prevalence table with every percentage is in
`thv/data/clause_repository_prevalence.md`. The old hand-written list is kept as
`clause_repository_starter_v1.yaml`, and is no longer used.

## Step 1: get the datasets (Windows)

Install Git for Windows if needed (https://git-scm.com/download/win), then:

```bat
cd C:\thv-impl
mkdir datasets
cd datasets
git clone --depth 1 https://github.com/TheAtticusProject/cuad
git clone --depth 1 -b gh-pages https://github.com/stanfordnlp/contract-nli
cd ..
```

Without Git, download CUAD's `data.zip` from the GitHub page, and `contract-nli.zip`
from https://stanfordnlp.github.io/contract-nli/.

## Step 2: (optional) rebuild the clause list yourself

```bat
thv derive-clauses --cuad datasets\cuad --contractnli datasets\contract-nli\resources\contract-nli.zip
```

This reproduces the bundled file and records the SHA-256 of each dataset. Try
`--threshold 0.4` or `0.6` to see how sensitive the list is; report that in the paper.

## Step 3: benchmark the components against lawyer labels (no LLM needed)

```bat
thv bench --cuad datasets\cuad --contractnli datasets\contract-nli\resources\contract-nli.zip --out bench
start bench\bench_report.md
```

The first run downloads SBERT and the DeBERTa NLI model, about 1 GB. On a laptop CPU,
expect roughly 30–90 minutes. Add `--limit 10` first for a quick check.

The report gives:

- **Clause verifier vs CUAD** (official test split, 102 contracts):
  - precision, recall, F1, AUROC and the confusion matrix, with τ tuned on held-out
    train contracts;
  - three variants: description only, description + exemplars, and per-category τ;
  - a breakdown per category, and for service-type contracts only.
- **Support scorer vs ContractNLI** (official test split, 123 NDAs):
  - whether the scorer recognises statements the contract really supports;
  - δ tuned on the dev split;
  - an ablation over α: similarity only, NLI only, and combined (Eq. 14);
  - the share of *contradicted* statements wrongly accepted as supported, which is the
    error that matters for hallucination detection.

These replace the paper's Table 10 and give a real basis for Tables 2 and 5.

**Pipeline check:** a run here with crude stand-in models (not SBERT/DeBERTa)
completed the full benchmark. Its numbers are not results. It did show that a single
global τ collapses to "everything present" for rare clause types, while per-category
thresholds help, so expect the real run to show this too.

## Step 4: generate drafts and measure them automatically

```bat
thv init-cases --out cases.jsonl --per-cell 50 --dev-per-cell 0 --jurisdictions US
thv load-cases --db route1.db --cases cases.jsonl
thv generate --db route1.db --method THV --kind thv --llm ollama:llama3:8b
thv generate --db route1.db --method "Llama-3 Direct" --kind direct --llm ollama:llama3:8b
thv generate --db route1.db --method "THV -StructuredPrompt" --kind thv --ablate structured_prompt --llm ollama:llama3:8b
thv evaluate --db route1.db --out results --reference THV --no-review
```

`--no-review` reports CCS, CCI and HR per method with bootstrap confidence intervals
and paired significance tests. Use US cases: the source contracts are mostly US.

## What the revised paper can claim

**Keep (method):** the framework, structured prompting, the clause verifier, the
hallucination assessor, the algorithms, and the trust score as a *design*.

**Results section, rebuilt:**

1. **Clause list derivation.** The prevalence tables, the 50% rule and a threshold
   sensitivity check.
2. **Verifier accuracy on CUAD.** A real confusion matrix in place of Table 10, the
   per-category F1, and the exemplar and per-category-τ ablations.
3. **Support scorer on ContractNLI.** P/R/F1/AUROC, the α ablation, and the rate at
   which contradicted statements are accepted.
4. **Generation study.** CCS and HR of THV against the baselines and ablations on
   generated NDAs and service agreements, with CIs and significance tests. Then
   (a) report CCS as verifier-measured, and (b) give the verifier's own error rate
   from part 2 alongside it.

**Drop:** the 3,000-contract expert study, EAR, LVS, HAR, HRE, the Trust Score
*values*, the lawyer panel and reliability statistics, the matched-interface
experiment, Tables 6–9 and 11 as written, and JACW, CHTC and BITC.

**Reframe:**

- **Title:** something like *"Verification-Guided LLM Contract Drafting:
  Data-Derived Clause Requirements and Hallucination Screening Evaluated on
  Lawyer-Annotated Benchmarks"*.
- **Human-in-the-loop:** describe it as part of the deployment design, *not
  evaluated in this study*.
- **Future work:** a lawyer-reviewed study.

**Limitations to state:**

- The source contracts are mostly US.
- CUAD lacks confidentiality, payment, force majeure and dispute-resolution
  categories.
- There is no legal-requirement tier, because the datasets show practice, not law.
- Employment contracts are excluded.
- Generated-draft CCS is measured by the verifier itself; its CUAD error rates bound
  how far that number can be trusted.

## Citations to add

- D. Hendrycks, C. Burns, A. Chen, S. Ball. *CUAD: An Expert-Annotated NLP Dataset for
  Legal Contract Review.* NeurIPS Datasets and Benchmarks, 2021.
- Y. Koreeda, C. D. Manning. *ContractNLI: A Dataset for Document-level Natural
  Language Inference for Contracts.* Findings of EMNLP, 2021.
