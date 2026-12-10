# Locked aggregate results

Numeric cells are copied from completed artifacts; no new external inference or selection was run while packaging. `input_provenance.json` binds the original files; only absolute path metadata is replaced by environment-variable tokens. Scripts used for extraction and verification are retained in the parent project's `workers_dgx/ML2REPO/` workstream.

| Files | Original project source | Interpretation |
| --- | --- | --- |
| `itune_locked.json`, `itune_metrics.csv`, `itune_confusion.csv`, `itune_paired.csv` | `ITUNE/external_results.json`; report `reports/ITUNE.md` | Primary locked four-member ITUNE policy, old Paper/I comparators and FULLB B7. Scoped published/restricted/exam/companion panels;18 retained paired tests with the original 36-test correction. |
| `b7_members_fullb.json`, `b7_members_metrics.csv`, `b7_members_confusion.csv` | `FULLB/compact/external_results.json`; audit `reports/FULLB_FIN.md` | Only b7/existing_A/existing_I. Compact preprocessing and source-refitted individual cutoffs; do not relabel these as old Paper/A/I pipelines. |
| `ext_primary_historical.json`, `ext_primary_metrics.csv`, `ext_primary_confusion.csv`, `ext_primary_mcnemar.json`, `operating_points.csv` | `EXT_primary/results/metrics.json`; report `reports/EXT_primary.md` | Historical Paper/A/I panels. DDR3,759/IDRiD103 are pre-restriction results. Messidor image/exam cluster intervals and empirical ROC operating points. |
| `legacy_corrected_metrics.csv`, `legacy_corrected_paired.csv` | `FIX2/corrected_tables/final/{grading_metrics,paired_comparisons}.csv`; report `reports/FIX2.md` | Only Paper/A/I grading family; confirmed and confirmed+ambiguous restrictions kept distinct, with original adjusted p-values. Do not shrink/recompute their historical Holm family after filtering. |

`configs/itune_locked.json` stores the policy; `configs/b7_members_locked.json` stores the individual FULLB calibration parameters. No new DINOv2 singleton external table or other architecture comparison is published here.

Messidor audited1,534 images/691 complete exams is primary. ITUNE restricted DDR/IDRiD uses3,562/100, not3,759/103. The1,744-eye Messidor companion is an optional sensitivity table, not independent validation or additional model selection. Undefined metrics are null; finite bootstrap counts remain visible.

Run `python scripts/check_results.py` to verify aggregate confusion totals, accuracy, QWK and CSV/JSON consistency. It requires no datasets or weights. Published p-values, CIs and test-family metadata are archived facts; a fresh evaluator invocation defines its own explicitly stated family.

Holm-adjusted p-values are reproduced exactly from the original locked analysis, whose correction family also contained additional panels that are outside the scope of this repository; they are therefore conservative for the panels reported here.

The course report also uses `report_implementation.json` (code/config trace, aggregate source counts and original evidence hashes), `report_a_restricted_confusion.json` (A-only aggregate matrices from matching FIX2 restricted scores), and `report_example_metadata.json` (aggregate parameters/dimensions for the requested APTOS training-image illustration; no case identity). These exports add no training or external inference. See [`report/README.md`](../report/README.md) for the report build and independent number verifier.
