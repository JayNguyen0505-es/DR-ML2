# Reproduction guide

## CPU checks and published numbers

From the repository root, install the environment described in `environment.md`, then run `bash scripts/check.sh`. No dataset, checkpoint, network download or GPU is needed after dependencies are installed. `results/` can be inspected directly. `scripts/render_tables.py` derives compact Markdown tables from the locked aggregate JSON; it never selects another policy.

## Source manifests and historical training

Obtain datasets directly under their own terms. Set `DR_DATA_ROOT` and `DR_WEIGHTS_DIR`. All produced files stay under ignored `artifacts/`.

```sh
python scripts/rebuild_manifests.py build-a --config configs/manifests.yaml
python scripts/cache.py --manifest artifacts/manifests/manifest.csv --size 600
python scripts/rebuild_manifests.py import --input "$DR_PROJECT_ROOT/I_ms768/manifest.csv" --output artifacts/manifests/i_historical.csv
python scripts/prepare_i_manifest.py --input artifacts/manifests/i_historical.csv
python scripts/cache.py --manifest artifacts/manifests/manifest_768.csv --size 768
python scripts/train_stage1.py --config configs/stage1.yaml
python scripts/train_stage2.py --config configs/stage2.yaml
python scripts/train_a.py --config configs/a.yaml
python scripts/train_i.py --config configs/i.yaml
python scripts/rebuild_fullb.py --config configs/fullb_manifests.yaml
```

The example YAMLs default to CPU for portability. Full B7 training on CPU is impractical; use the central heavy wrapper and private CUDA config copies on the DGX. Stage2/A/I initializers refer to the historical private weight filenames in `checkpoints.md`; point a new experiment's configs to newly produced checkpoints if rebuilding the lineage. Stage1/2 original invocation settings are incomplete; their YAMLs expose script defaults, not a claim of exact historical training reproduction. A/I schedules come from their completed run configs. FULLB historical reconstruction additionally requires the original licensed audit files, not just fresh raw dataset downloads.

After FULLB rebuild, point `configs/b7.yaml`'s training/selection paths to `artifacts/manifests/fullb/{train,select}.csv` (or import those exact files into its default manifest paths), then run `train_b7.py`. The fixed plan is13 epochs with the saved source patience implementation; the original amended run completed12, selected epoch1 raw. No time-budget or batch search is repeated. `calibrate_b7.py --input artifacts/b7_source_scores --output artifacts/b7_policy.json` reproduces the singleton's source-only single/D4 gate and Vcal coordinate cutoffs. Input files are `select.csv`, `cal.csv`, `select_single.csv`, `select_d4.csv`, `cal_single.csv`, `cal_d4.csv`; score files require `id,source,grade,score` and local patient keys in the manifests. B7's historical policy was single.

## ITUNE source calibration replay

Use the already frozen five admitted streams in `configs/itune_streams.json`. This is a replay over the completed candidate family; it does not rerun pilot runtime admission or expand the candidate set. Recover `train.csv`/`select.csv`/`cal.csv` from the exact FULLB snapshot. For each stream, place source score files at `artifacts/source_scores/<stream>/{select,cal}.csv`, with `id,source,grade,score` and IDs matching the manifests. I896single is required only for candidate-search replay; it is not in the deployed locked ensemble. Four-core members must use the exact checkpoints, sizes, crop/CLAHE choices and view policies in the lock.

```sh
python scripts/calibrate_itune.py --config configs/itune.yaml
```

The script rebuilds/excludes deterministic pilot groups, checks source/patient separation, executes original nested3×3 selection, and writes input hashes, fold predictions and a new replay lock under `artifacts/itune/`. Never use target scores as inputs. The shipped historical lock stays unchanged. The maximized OOF score and the nested procedure estimate remain separate. On the original snapshot, final16-bootstrap refitting reproduces the four frozen cutoffs exactly to numerical tolerance; historical membership/target-exposure limitations still apply.

## Locked inference, combination and evaluation

Import the licensed external manifest with `rebuild_manifests.py import`. Generate member scores with `infer.py --config configs/infer_<member>.yaml`. This is CPU-compatible; any DGX GPU call must use the light wrapper. Files commit32-image chunks and verify checkpoint/manifest identities. Historical Paper/I comparators have their own YAMLs and their old cutoffs. Compact A/I members must not be substituted with historical raw scores.

Put the four CSVs at `artifacts/members/{I768single,A600single,B7512single,DINO518d4}.csv`, then:

```sh
python scripts/ensemble.py --members artifacts/members --output artifacts/itune_scores.csv
```

The output contains continuous `score` and locked ordinal `pred`. To evaluate a table containing one or more model columns, use `id,grade,exam` plus `<name>_score,<name>_pred`:

```sh
python scripts/evaluate.py --scores artifacts/evaluation.csv --models Paper I B7 ITUNE --draws 2000 --seed 42 --output artifacts/evaluation.json
```

For Messidor complete-exam analysis, `scripts/aggregate_exams.py` groups max eye score/grade, drops incomplete pairs and applies the same frozen monotone decoder. For other releases, image ID is the fallback cluster only when patient/exam metadata are unavailable. `--screening` adds descriptive target-derived ROC endpoints; it must not modify frozen cutoffs or select an ensemble. Historical published p-value families are copied in `results/`; a fresh invocation adjusts only its own listed comparisons.

Use the exact cohort restrictions from the historical snapshot for numeric reproduction. ITUNE primary DDR/IDRiD is3,562/100; full pre-audit3,759/103 and confirmed-only DDR3,631 are different panels. Neither a new random split nor a guessed MAPLES label crosswalk reproduces these results. Optional proxy values are pre-existing numeric sensitivity tables only.
