# Limitations

- All completed grader training is single seed. Bootstrap draws, raw/EMA variants and epochs are not independent training seeds.
- Historical external outcomes were known before later registered analyses. Source-only current selection is not prospective external validation.
- B7 inherits Stage1→A→I task-trained weights. Exact Stage1 membership and complete upstream pretraining identities are unavailable.
- A/I source validation also selected historical checkpoints; ITUNE nesting does not remove that reuse.
- Paper-stage YAMLs expose original script defaults; the full historical commands/configuration cannot be recovered from checkpoints alone. Historical full training replay is not certified.
- Resolution, preprocessing, training schedule, initialization and cutoffs change together. Comparisons evaluate pipelines and do not isolate a causal resolution or architecture effect.
- ITUNE's four-member policy includes one DINOv2 member. It is not B7-only. No gain over B7 is established on the primary audited image panel: ΔQWK+0.0031,95%CI[-0.0101,+0.0156],Holm p 1.
- DDR/IDRiD do not have complete patient linkage. Release exams are not guaranteed unique people across visits. Statistical intervals omit training, selection and cutoff-estimation uncertainty.
- Restricted cohorts address observed/ambiguous overlap, not inherited exposure. Full and restricted denominators cannot be mixed.
- MAPLES Canadian published grades and ICDR differ. Its official test is nested within the pooled198 images; pooled published labels favor Paper. Optional historical proxy grades are incomplete, not clinical adjudication.
- Frozen screening sensitivity can improve while specificity falls. Target-derived ROC operating points are descriptive and unsuitable as validated deployment cutoffs.
- No clinical benefit, general superiority, seed robustness, equivalence or state-of-the-art claim follows from these tables.
- No data or weights are distributed. Exact reruns require authorized downloads, the original audit/source snapshot, licensed private checkpoints and the recorded software/precision paths. CPU smoke tests exercise plumbing; they do not replace full network or training reproduction.

The A and I selected-row snapshots differ (25,812 vs 19,625 total). Rebuilding A's original sampling pool does not recover I's later cache-based selection. Exact I replay needs its archived manifest; the selection-change history is not inferred or repaired retrospectively.
