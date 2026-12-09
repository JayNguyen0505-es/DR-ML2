# Protocol and source-only locking

The course project contains the EfficientNet-B7 grading lineage and the completed ITUNE calibration/ensemble analysis. It reports completed results; packaging does not train or select another model.

## Graders and preprocessing

The Paper model is a timm `tf_efficientnet_b7_ns` encoder, CBAM channel/spatial attention and a scalar regression head. Labels are ordinal integers 0–4. Stage1 pretrains on EyePACS with Smooth-L1 and AdamW; Stage2 fine-tunes on APTOS fold0 with Smooth-L1, AdamW, cosine decay and original/horizontal/vertical validation-score averaging. Nelder–Mead maximizes validation QWK for four cutoffs. The historical Stage1 script uses an image-stratified 90/10 split, not a patient split. Exact historical Stage1 membership and all original invocation settings are unavailable. The stage1/2 YAMLs expose the script defaults as a reproduction specification; they are not recovered execution logs.

The common conceptual preprocessing is gray>7 crop → CLAHE on Lab lightness (clip2, tile8×8) → resize → ImageNet normalization. The actual code paths differ and are retained:

| Path | Crop | Resize | Normalization / pooling / layout |
| --- | --- | --- | --- |
| Original Paper dataset | Nonempty foreground rows/columns | Albumentations linear | Albumentations normalize; adaptive average pool; NCHW |
| A/I cached training | Foreground bounding rectangle | OpenCV linear | Albumentations normalize; adaptive average pool; channels_last |
| Historical locked Paper/I external | Foreground bounding rectangle | Albumentations linear | Albumentations normalize; adaptive average pool; NCHW |
| FULLB B7 and repacked A/I | Foreground bounding rectangle | OpenCV AREA | Explicit tensor ImageNet normalize; FP32 spatial mean; channels_last |
| Locked DINOv2 member | Foreground bounding rectangle; RGB without CLAHE | OpenCV AREA, 518px | Explicit ImageNet normalize; eight D4 views; channels_last |

These differences can change raw scores. `existing_I` and historical `I` are different evaluated pipelines despite sharing inherited weights. ITUNE uses the compact member paths; Paper/I comparator rows retain their historical paths and cutoffs.

## Source training and selection

A uses APTOS, EyePACS and FGADR at 600px, initialized from Stage1 (not Stage2). APTOS reproduces the original five-fold `StratifiedGroupKFold(seed42)` assignments with image ID as group and fold0 held out. EyePACS splits original patients 90/10, seed42. FGADR uses a stratified 85/15 split because specialist lists cover lesion-positive images only. A's selected EyePACS training subset keeps all positive grades and an equal random grade0 count. Every A/I epoch draws equal source shares, with square-root inverse class-frequency sampling within source. Domain augmentations add gamma, blur, down/up-scaling, JPEG and stronger color jitter. Pooled-source validation cutoffs and mean per-source QWK select checkpoints. A completed six epochs, 3,744 draws/epoch; epoch6 won. I initializes from A, uses 768px and 1e-5 initial LR, and completed ten epochs, 5,856 draws/epoch; epoch5 won. Both use effective batch16, BF16 training/validation, cosine to1e-6 and activation checkpointing.

The A narrative and archived original manifest select 21,288 training / 4,524 validation images (25,812 total). I used a later selected-row snapshot: 17,868 / 1,757 (19,625 total), including EyePACS 13,374 / 747. Its report explicitly records this discrepancy. The original A manifest builder alone does not reconstruct that later selection; import the authorized `I_ms768/manifest.csv` snapshot before rebuilding I's cache. Do not relabel a new run over all original A rows as exact I reproduction.

FULLB B7 initializes from historical I. The screened source pool retains every eligible source image; the sampler gives one complete random traversal plus weighted extra draws to 2N. The weights balance sources and square-root class counts. Augmentations are deterministic in `(seed, epoch, occurrence position)` so prefetched rows do not advance the committed sampler cursor. Training uses frozen BN statistics, Smooth-L1, AdamW, effective batch32, FP32 residual/head safeguards with BF16 autocast, gradient clipping1, raw/EMA comparisons, 10% warmup and cosine to1e-6. The completed run used 512px, microbatch8, a planned13 epochs and completed12 under its amendment; epoch1 raw was selected. The packaged source patience rule is the saved implementation (minimum7 epochs, patience5). The earlier manual/amended completion history cannot be inferred merely by rerunning this rule. No claim is made that later epochs improved performance.

FULLB source manifests use conservative confirmed+ambiguous audit exclusions, EyePACS patient closure, source patient/exact perceptual-signature groups, cross-split exclusion, and deterministic SHA256 group partition into Vselect/Vcal. Counts: train35,961, Vselect3,155, Vcal1,359. These artifacts and group numbering must be recovered from the authorized project snapshot or rebuilt with `rebuild_fullb.py`; a fresh random split does not reproduce them. Each singleton chooses D4 only if it improves source QWK by≥0.002; its cutoffs are fitted on Vcal. FULLB's historical greedy ensemble admitted only B7. ITUNE below is a separate, later locked analysis and has four members.

## ITUNE admission and nested calibration

No grader weights are trained by ITUNE. Core streams are I768single, A600single, B7512single and DINO518d4. A deterministic pilot draws up to32 images per source from each source split, keeping patients together. Additional I768/flips, I768/D4 and I896/single streams were screened with source QWK and the registered wall-time gate; only I896single was admitted. Pilot groups are excluded from final Vselect evaluation, leaving3,059 cases. Vcal has1,359 cases.

Exactly40 policies combine five admitted singletons or one of three four-core providers (uniform mean, normalized nonnegative least squares without intercept, improvement-only greedy) with five decoders: pooled NM, source-balanced NM, 16 source-stratified patient-bootstrap averaged NM cutoffs, three complementary-fold averaged NM cutoffs, or source-balanced isotonic expected grade with half-integer cutoffs. Expected grade is source-fitted regression calibration, not native class probabilities.

Group key is source/original patient (fallback image ID). SHA256(seed42/group) mod3 defines outer folds; seed43 defines inner folds. Only Vcal fits parameters and only nonpilot Vselect ranks candidates. Each outer fit excludes that fold from Vcal; nested inner fitting also excludes its inner fold. Final OOF ranking uses mean source QWK, ties≤1e-8 resolved by lower view-pixel cost then name. Nested QWK estimates the selection procedure over this screened family. Historical checkpoint/source-validation reuse remains.

The one final candidate is **mean::bootstrap_nm**. Its four weights are exactly0.25. Frozen cutoffs are `[0.6871602426981553, 1.2612780639901757, 2.575226064771414, 3.3197843581438065]`. Nested mean-source QWK is 0.8912225072123506; maximized candidate OOF criterion is 0.9004250941624532 and is not an unbiased performance estimate. Parameters were refitted on all Vcal and locked before external score access. Original LOCK SHA256: `dc294a9a11f60e6263391dfb822bb0424c9b9c7c5e14a66f33427224f1404501`. The portable lock changes path strings and thus its file hash; numeric policy and original evidence identities remain intact. No three-B7 ensemble replaces this lock.

## External evaluation and statistics

All primary external forwards were FP32, batch1, no autocast, TF32 off. Cutoff equality enters the higher grade (`searchsorted(..., side='right')`). Messidor-2's Google Brain/Krause adjudicated ICDR labels differ from the unannotated ADCIS image release and from MAPLES Canadian diagnoses. Messidor/MAPLES never enter this package's fitting, selection or calibration routines.

The primary audited Messidor panel has1,534 images in843 release exams, including152 singleton eyes; complete bilateral exams number691. Exclusions from1,748 release eyes are4 ungradable,162 MAPLES IDs and48 potential renamed copies. The optional1,744-eye companion includes those210 overlap-related exclusions and is not independent replication. It has870 complete exams.

Exam grade and score are the maximum over the two eyes. Monotone decoding makes decoding max score agree with max ordinal prediction. Only complete left/right pairs enter the exam panel. Image-level uncertainty resamples entire release-exam clusters, preserving paired eyes; repeated visits of a person cannot be linked. Other releases fall back to image IDs when patient identifiers are unavailable.

ITUNE uses2,000 seed42 paired exam-cluster multinomial bootstrap draws in bounded batches100 and2,000 whole-cluster swaps with add-one correction for two-sided QWK tests. Holm adjustment covers36 unique policy/baseline/panel comparisons; duplicate full/restricted panels are aliases. Pointwise percentile CIs condition on fitted models/selection/calibration. Undefined draws retain finite counts. The evaluator exposes configurable draw counts for smoke checks; published tables retain the full protocol.

Historical EXT/U McNemar accuracy tests and their Holm families are copied separately. Exact image-level McNemar is descriptive when eyes are paired. QWK swaps and accuracy tests are different tests; their p-values must not be interchanged. `evaluate.py` adjusts only the pairs in its invocation, whereas published families remain as archived.

Operating points are historical EXT empirical ROC sensitivities at≥90/95% specificity and specificities at≥90/95% sensitivity. They are optimized again per exam bootstrap draw. These target-located cutoffs are descriptive endpoints, never frozen deployment thresholds or ITUNE re-selection. Frozen referable calls use grade≥2; anyDR uses grade≥1.

DDR/IDRiD primary ITUNE panels use conservative common restrictions:3,562/100 images. Historical EXT full panels have3,759/103. FIX2 confirmed-only DDR has3,631; confirmed+ambiguous has3,562. Never mix denominators, model pipelines or uncertainty families. MAPLES published labels have198 pooled/60 nested official-test cases, with197 in the common-restricted pooled sensitivity. The optional pre-existing mask-proxy tables are sensitivity references only; no mask processing is packaged.

## Code provenance and portability

`source_provenance.json` records original implementation hashes. Changes concern imports, environment/config paths, CPU device adapters, atomic output/resumption, explicit invalid-input failures, bounded IO, scope pruning and formatting. Model forward expressions, transforms, sampling weights, optimization objectives, tie rules and statistical formulas are retained. Original stage schedulers driven by old deadlines are replaced by the saved completed A/I schedules; no historic deadline governs reproduction. Full source regeneration needs licensed local manifests and original audit artifacts, and full network replay needs private weights. CPU checks establish arithmetic and packaging integrity, not newly replicated training or clinical validation.
