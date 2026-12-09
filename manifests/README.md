# Manifests

Only `aggregate_counts.csv` is published: stage, split, source, grade and aggregate count. Case IDs, patient keys, grades linked to IDs, image hashes and image paths are reconstructed locally under each dataset's terms. This is deliberately conservative for FGADR and uncertain label-redistribution permissions.

```sh
python scripts/rebuild_manifests.py build-a --config configs/manifests.yaml
python scripts/rebuild_manifests.py import --input "$DR_PROJECT_ROOT/I_ms768/manifest.csv" --output artifacts/manifests/i_historical.csv
python scripts/prepare_i_manifest.py --input artifacts/manifests/i_historical.csv
python scripts/rebuild_fullb.py --config configs/fullb_manifests.yaml
```

The A rebuild reproduces the saved five APTOS folds, patient-level EyePACS split and stratified FGADR split. FULLB rebuild additionally requires the authorized historical inventory, confirmed/ambiguous pairs and exact perceptual-signature archive; filenames are listed in the YAML. These audit artifacts are not substituted with a new split. On the original project snapshot, row IDs, grades, groups and partitions can be checked against `FULLB/phaseb/manifests/{train,select,cal}.csv`. Input file SHA256s are preserved in `results/input_provenance.json`.

For external locked cohorts or an already authorized local source manifest:

```sh
python scripts/rebuild_manifests.py import --input "$DR_PROJECT_ROOT/FULLB/phaseb/manifests/messidor.csv" --output artifacts/manifests/external.csv
```

Use `--root-map local_root_map.json` to map old path prefixes to current dataset locations; `--sha256` additionally hashes local images. That mapping file stays outside git. No credential discovery or automatic dataset download is performed.

Training schemas: `id,source,grade,split,path,cache` for A/I; FULLB adds local `patient,group,partition`. External schemas: `id,grade,path,exam,side` (Messidor) and optional `split,common_restricted`. Scores are stored only under ignored `artifacts/`.
