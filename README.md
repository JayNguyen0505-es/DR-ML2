# DR-ML2

Machine Learning 2 course project: five-grade diabetic-retinopathy grading with EfficientNet-B7+CBAM and the completed source-only ITUNE ensemble/calibration analysis. This repository packages the existing research pipeline and locked results; it includes no raw datasets or weights. The course PDF includes one requested APTOS source-training preprocessing example.

The B7 lineage is EyePACS Stage1 → multisource A/600px → progressive I/768px → FULLB B7/512px. Paper Stage2/APTOS branches from Stage1. The locked ITUNE ensemble has **four equal-weight members: I768single, A600single, B7512single and DINOv2/518px/D4**. It is not a B7-only ensemble. Its `mean::bootstrap_nm` policy and four cutoffs are preserved without re-selection.

## Course report

Read [the compiled report](report/main.pdf) or [the LaTeX source](report/main.tex). It explains the model lineage, exact transforms and sampling, source/external usage, locked ITUNE search, metrics, full main results with CIs, and implementation limitations. Numeric tables and vector charts are derived from `results/` with source-linked verification.

```sh
make -C report PYTHON=python3 all
```

The build needs NumPy/Matplotlib, pdfLaTeX, BibTeX and Poppler (`pdftotext`, `pdfimages`, `pdfinfo`). It performs no training or inference. See [report build instructions](report/README.md). The single photographic composite uses only an APTOS training image; no external-test image is included. Dataset terms continue to apply to that illustration.

## Completed external results

QWK; higher is better. Messidor-2 audited images are primary. Each row compares pipelines on the same stated cohort.

| Panel | N | Paper | A | I | B7-512 | ITUNE [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Messidor-2 images | 1534 | 0.7311 | 0.8100 | 0.8264 | 0.8393 | 0.8423 [0.8163, 0.8663] |
| Messidor-2 complete exams | 691 | 0.7455 | 0.8043 | 0.8339 | 0.8273 | 0.8455 [0.8140, 0.8734] |
| DDR restricted | 3562 | 0.7017 | 0.8254 | 0.8294 | 0.8167 | 0.8402 [0.8235, 0.8550] |
| IDRiD restricted | 100 | 0.7365 | 0.7368 | 0.7677 | 0.7235 | 0.7345 [0.6403, 0.8059] |

ITUNE's primary accuracy is 0.7725, frozen referable sensitivity 0.7624 and specificity 0.9829. Its paired image QWK difference versus Paper is +0.1113 [0.0812,0.1465], Holm p 0.01799; versus B7 it is +0.0031 [-0.0101,0.0156], Holm p 1. A general gain over B7 is unsupported. No clinical-benefit or training-seed-robustness claim is made.

Paper/I/B7/ITUNE cells and ITUNE CIs come from `ITUNE/external_results.json`; historical A cells come from EXT, with restricted DDR/IDRiD A from FIX2 confirmed+ambiguous tables. Different analysis families have different archived uncertainty. Full precision, accuracy/AUCs, confusion matrices, per-grade recall, paired tests and operating points are under [`results/`](results/README.md). Individual compact A/I member results with their own source-refitted cutoffs are reported separately in `b7_members_metrics.csv`; their preprocessing differs from historical A/I.

## Quick CPU check

Use Python 3.12 and a compatible PyTorch installation; see [environment notes](docs/environment.md) for observed research versions and platform limits.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -e . --no-deps
bash scripts/check.sh
```

The checks need no images/checkpoints and perform no downloads after dependency installation. The synthetic smoke pipeline runs preprocessing, two tiny CPU optimization steps, locked ensembling, exam aggregation and bootstrap evaluation. It does not train EfficientNet or reproduce an external network forward.

## Reproduce the research stages

See the [step-by-step guide](docs/reproduce.md). Every stage has a YAML configuration and a script:

| Stage | Entry point | Configuration / inputs |
| --- | --- | --- |
| Licensed source manifests/cache | `rebuild_manifests.py`, `cache.py` | `configs/manifests.yaml` |
| Stage1 EyePACS / Stage2 APTOS | `train_stage1.py`, `train_stage2.py` | `configs/stage1.yaml`, `stage2.yaml` |
| A/600 / I/768 | `train_a.py`, `train_i.py` | `configs/a.yaml`, `i.yaml`; I needs its historical selected-row manifest |
| FULLB screened source manifests | `rebuild_fullb.py` | `configs/fullb_manifests.yaml`; authorized historical audit files |
| B7-512 / singleton calibration | `train_b7.py`, `calibrate_b7.py` | `configs/b7.yaml`; separate source select/cal scores |
| Nested ITUNE calibration replay | `calibrate_itune.py` | `configs/itune.yaml`; five historically admitted source streams |
| Locked FP32 member inference | `infer.py` | `configs/infer_*.yaml`; private [checkpoints](docs/checkpoints.md) |
| Fixed ITUNE score combination | `ensemble.py` | `configs/itune_locked.json`; exactly four aligned member CSVs |
| Exam aggregation / metrics / paired tests | `aggregate_exams.py`, `evaluate.py` | Frozen scores and release exam metadata |

Set dataset/checkpoint roots through environment variables, and keep all produced data under ignored `artifacts/`. Full research replay requires licensed datasets, original source/audit manifests and matching private weights. A's original 25,812-case selection differs from I's 19,625-case snapshot; scripts/documentation preserve this distinction. Original Paper training invocations are incomplete, so its YAMLs expose historical script defaults rather than claiming recovered execution logs. Future shared-DGX GPU calls must use `scripts/gpu_stage.sh` and the central project wrapper; packaging and CPU tests start no GPU job.

## Dataset downloads and licenses

Download directly from [EyePACS2015](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/data), [APTOS2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data), [FGADR](https://csyizhou.github.io/FGADR/), [Messidor-2](https://www.adcis.net/en/third-party/messidor2/), [DDR](https://github.com/nkicsl/DDR-dataset) and [IDRiD](https://idrid.grand-challenge.org/Rules/). Source training uses only EyePACS/APTOS/FGADR. Messidor-2, DDR and IDRiD are evaluation-only. Dataset terms differ: Kaggle competition rules; FGADR noncommercial/no redistribution; Messidor research/education/no redistribution; DDR repository MIT with release terms checked separately; IDRiD registration/citation terms. See [permissions and citations](docs/datasets.md). MIT applies to project code, not datasets or weights. Restricted labels and identifiers are rebuilt locally; no credentials are needed for the CPU checks.

## Evidence boundaries and layout

Historical target review, single-seed training, incomplete Stage1 membership, inherited Stage1→A→I→B7 exposure, limited patient linkage and changing preprocessing/cutoffs remain explicit. Read [protocol](docs/protocol.md), [leakage audit](docs/leakage_audit.md) and [limitations](docs/limitations.md) before using the tables. The package contains grading/calibration only; no explanation or lesion-processing pipeline is included.

`src/dr_ml2/` contains data, preprocessing, models, training, calibration, ensemble, evaluation and statistics. `configs/` stores portable stage recipes and frozen policies; `scripts/` provides stage entry points; `tests/` contains CPU checks; `results/` stores aggregate locked evidence; `manifests/` explains local rebuilds; `docs/` records methods, provenance and reproduction limits. Transfer this local repository with its Git bundle; nothing is pushed automatically.
