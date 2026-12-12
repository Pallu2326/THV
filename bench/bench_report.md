# THV component benchmarks on lawyer-annotated public data

> Models: sentence-transformers/all-mpnet-base-v2; cross-encoder/nli-deberta-v3-base.

## clause verifier vs CUAD

Run: encoder=sentence-transformers/all-mpnet-base-v2, n_exemplar_pool=328, n_dev=80, n_test=102, n_test_service_type=20, bootstrap_resamples=1000, seconds=11060.212

Test split, mean [95% bootstrap CI over documents].

| Variant | Threshold | Precision % | Recall % | F1 % | Accuracy % | AUROC | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| always present (trivial baseline) | n/a | 30.9 [27.9, 34.2] | 100.0 [100.0, 100.0] | 47.2 [43.6, 51.0] | 30.9 [27.9, 34.2] | – | 1135 | 2537 | 0 | 0 |
| description only, global threshold | 0.373 | 42.9 [39.9, 46.1] | 83.1 [79.4, 86.2] | 56.6 [53.6, 59.5] | 60.6 [57.7, 63.6] | 0.738 [0.712, 0.762] | 943 | 1253 | 192 | 1284 |
| description only, per-category thresholds | per category | 54.7 [51.3, 58.3] | 78.6 [75.1, 82.0] | 64.5 [61.8, 67.1] | 73.3 [70.6, 75.7] | 0.738 [0.712, 0.762] | 892 | 739 | 243 | 1798 |
| description + exemplars, global threshold | 0.549 | 41.7 [38.7, 44.8] | 75.9 [71.6, 80.0] | 53.8 [50.7, 56.8] | 59.7 [56.6, 62.5] | 0.694 [0.666, 0.720] | 861 | 1204 | 274 | 1333 |
| description + exemplars, per-category thresholds | per category | 53.0 [49.7, 56.4] | 80.1 [77.1, 83.2] | 63.8 [61.3, 66.2] | 71.9 [69.0, 74.4] | 0.694 [0.666, 0.720] | 909 | 807 | 226 | 1730 |

Only the 8 clauses in the service-agreement expected list (Parties, Agreement Date, Effective Date, Expiration Date, Governing Law, Termination For Convenience, Anti-Assignment, Cap On Liability):

| Variant | Precision % | Recall % | F1 % | Accuracy % | AUROC |
|---|---|---|---|---|---|
| always present (trivial baseline) | 70.0 [66.1, 73.9] | 100.0 [100.0, 100.0] | 82.3 [79.6, 85.0] | 70.0 [66.1, 73.9] | – |
| description only, global threshold | 83.4 [80.2, 86.3] | 86.3 [81.6, 90.8] | 84.9 [82.1, 87.4] | 78.4 [75.1, 81.6] | 0.796 [0.756, 0.833] |
| description only, per-category thresholds | 81.3 [78.2, 84.3] | 92.3 [88.2, 95.7] | 86.5 [83.8, 88.7] | 79.8 [76.3, 82.8] | 0.796 [0.756, 0.833] |
| description + exemplars, global threshold | 77.9 [74.1, 81.0] | 76.7 [71.4, 81.8] | 77.3 [73.5, 80.6] | 68.5 [64.7, 72.1] | 0.681 [0.629, 0.725] |
| description + exemplars, per-category thresholds | 78.8 [75.1, 81.9] | 94.4 [91.4, 96.8] | 85.9 [83.4, 88.1] | 78.3 [74.8, 81.2] | 0.681 [0.629, 0.725] |

**Recommended for the pipeline (chosen on dev data):** description only, per-category thresholds (dev AUROC 0.714). Written to thresholds.json.

Per category (description + exemplars, per-category thresholds):

| Category | Prevalence % | Precision % | Recall % | F1 % | AUROC |
|---|---|---|---|---|---|
| Parties | 100.0 | 100.0 | 99.0 | 99.5 | – |
| Agreement Date | 91.2 | 91.0 | 97.8 | 94.3 | 0.556 |
| Effective Date | 68.6 | 70.9 | 87.1 | 78.2 | 0.615 |
| Expiration Date | 76.5 | 84.7 | 92.3 | 88.3 | 0.847 |
| Renewal Term | 25.5 | 40.4 | 73.1 | 52.1 | 0.746 |
| Notice Period To Terminate Renewal | 15.7 | 25.0 | 43.8 | 31.8 | 0.680 |
| Governing Law | 81.4 | 91.9 | 95.2 | 93.5 | 0.911 |
| Non-Compete | 22.5 | 38.9 | 60.9 | 47.5 | 0.759 |
| Exclusivity | 32.4 | 37.5 | 90.9 | 53.1 | 0.688 |
| No-Solicit Of Customers | 6.9 | 7.7 | 14.3 | 10.0 | 0.692 |
| Competitive Restriction Exception | 15.7 | 33.3 | 68.8 | 44.9 | 0.738 |
| No-Solicit Of Employees | 9.8 | 14.3 | 50.0 | 22.2 | 0.780 |
| Non-Disparagement | 6.9 | 50.0 | 14.3 | 22.2 | 0.636 |
| Termination For Convenience | 28.4 | 36.6 | 89.7 | 52.0 | 0.696 |
| Rofr/Rofo/Rofn | 16.7 | 24.4 | 64.7 | 35.5 | 0.701 |
| Change Of Control | 25.5 | 28.9 | 84.6 | 43.1 | 0.641 |
| Anti-Assignment | 70.6 | 81.5 | 91.7 | 86.3 | 0.770 |
| Revenue/Profit Sharing | 34.3 | 69.0 | 57.1 | 62.5 | 0.799 |
| Minimum Commitment | 31.4 | 47.8 | 68.8 | 56.4 | 0.709 |
| Volume Restriction | 16.7 | 25.0 | 58.8 | 35.1 | 0.653 |
| Ip Ownership Assignment | 22.5 | 46.9 | 65.2 | 54.5 | 0.785 |
| Joint Ip Ownership | 6.9 | 9.4 | 42.9 | 15.4 | 0.672 |
| License Grant | 49.0 | 80.0 | 80.0 | 80.0 | 0.869 |
| Non-Transferable License | 21.6 | 33.3 | 45.5 | 38.5 | 0.668 |
| Affiliate License-Licensor | 5.9 | 44.4 | 66.7 | 53.3 | 0.908 |
| Affiliate License-Licensee | 11.8 | 20.5 | 75.0 | 32.1 | 0.725 |
| Irrevocable Or Perpetual License | 12.7 | 36.4 | 30.8 | 33.3 | 0.767 |
| Post-Termination Services | 28.4 | 36.8 | 86.2 | 51.5 | 0.679 |
| Audit Rights | 37.3 | 59.6 | 73.7 | 65.9 | 0.802 |
| Uncapped Liability | 12.7 | 35.7 | 38.5 | 37.0 | 0.861 |
| Cap On Liability | 43.1 | 58.1 | 97.7 | 72.9 | 0.843 |
| Liquidated Damages | 13.7 | 20.0 | 71.4 | 31.2 | 0.735 |
| Warranty Duration | 9.8 | 60.0 | 60.0 | 60.0 | 0.923 |
| Insurance | 31.4 | 50.0 | 75.0 | 60.0 | 0.777 |
| Covenant Not To Sue | 23.5 | 45.5 | 41.7 | 43.5 | 0.824 |
| Third Party Beneficiary | 5.9 | 7.3 | 66.7 | 13.1 | 0.727 |

## hallucination support scorer vs ContractNLI

Run: encoder=sentence-transformers/all-mpnet-base-v2, nli=cross-encoder/nli-deberta-v3-base, top_k=5, n_dev=61, n_test=123, positive=Entailment, bootstrap_resamples=1000, seconds=3604.962

Test split, mean [95% bootstrap CI over documents].

| Variant | Threshold | Precision % | Recall % | F1 % | Accuracy % | AUROC | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| always supported (trivial baseline) | – | 46.3 [43.1, 49.5] | 100.0 [100.0, 100.0] | 63.3 [60.3, 66.3] | 46.3 [43.1, 49.5] | – | 968 | 1123 | 0 | 0 |
| similarity only (alpha=1) | 0.638 | 57.3 [54.4, 60.1] | 88.0 [84.8, 91.0] | 69.4 [66.8, 71.9] | 64.1 [62.1, 66.4] | 0.763 [0.741, 0.786] | 852 | 634 | 116 | 489 |
| NLI only (alpha=0) | 0.009 | 63.9 [60.4, 67.1] | 72.6 [69.9, 75.4] | 68.0 [65.3, 70.3] | 68.3 [66.4, 70.2] | 0.749 [0.729, 0.769] | 703 | 398 | 265 | 725 |
| combined (alpha=0.5) | 0.076 | 64.4 [60.9, 67.6] | 73.0 [70.3, 75.7] | 68.4 [65.8, 70.8] | 68.8 [67.0, 70.6] | 0.759 [0.738, 0.779] | 707 | 391 | 261 | 732 |

- always supported (trivial baseline): 100.0% [100.0, 100.0] of the 220 contradicted statements accepted as supported.
- similarity only (alpha=1): 69.1% [61.8, 75.6] of the 220 contradicted statements accepted as supported.
- NLI only (alpha=0): 20.0% [14.3, 26.3] of the 220 contradicted statements accepted as supported.
- combined (alpha=0.5): 20.0% [14.3, 26.3] of the 220 contradicted statements accepted as supported.

Per topic (combined (alpha=0.5)):

| Topic | Precision % | Recall % | F1 % | AUROC |
|---|---|---|---|---|
| Explicit identification | 32.1 | 37.5 | 34.6 | 0.632 |
| Confidentiality of Agreement | 39.3 | 95.7 | 55.7 | 0.746 |
| No reverse engineering | 14.4 | 100.0 | 25.2 | 0.953 |
| Permissible development of similar information | 67.8 | 83.6 | 74.8 | 0.687 |
| Permissible acquirement of similar information | 77.5 | 96.9 | 86.1 | 0.794 |
| No licensing | 73.0 | 97.7 | 83.6 | 0.726 |
| Return of confidential information | 43.9 | 48.6 | 46.2 | 0.567 |
| Permissible copy | 29.8 | 58.3 | 39.4 | 0.735 |
| No solicitation | 45.2 | 67.9 | 54.3 | 0.753 |
| Survival of obligations | 84.0 | 53.2 | 65.1 | 0.753 |
| None-inclusion of non-technical information | 0.0 | 0.0 | – | 0.362 |
| Permissible post-agreement possession | 57.1 | 60.6 | 58.8 | 0.731 |
| Inclusion of verbally conveyed information | 97.4 | 50.7 | 66.7 | 0.743 |
| Limited use | 83.7 | 100.0 | 91.2 | 0.553 |
| Sharing with employees | 93.1 | 58.1 | 71.5 | 0.725 |
| Sharing with third-parties | 86.8 | 42.9 | 57.4 | 0.674 |
| Notice on compelled disclosure | 92.6 | 81.8 | 86.9 | 0.929 |
