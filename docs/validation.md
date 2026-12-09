# Validation performed while packaging

All checks used CPU, two numerical threads and CUDA visibility disabled. No real-data training or external network forward was performed.

- 17 pytest tests passed, including tiny-model A/I epoch/resume and FULLB training-loop checks.
- The independent CPU synthetic smoke passed. Tiny-model CPU Paper Stage1/Stage2 epoch-and-resume adapters also passed.
- 482 aggregate checks verified confusion totals, accuracy, QWK and CSV/JSON consistency.
- 47 original/locked parity checks passed: four-member ensemble scores/grades on all five cached external cohorts, primary Messidor bootstrap intervals for every comparator, original crop/CLAHE and all five APTOS folds.
- The FULLB rebuild matched every column/row/group/partition of the original train/select/cal manifests (35,961/3,155/1,359 rows).
- The final 16-bootstrap source calibration reproduced all four original ITUNE cutoffs to1e-14 tolerance.
- Full B7 state dictionaries loaded across Paper/compact factories; a small synthetic CPU forward agreed. The locked DINOv2 factory has the scalar regression head.
- Ruff and Black checks passed (69 Python files). Exact original input and packaged-code hashes are recorded in `source_provenance.json`; result fingerprints are in `../results/input_provenance.json`.

`validation.json` contains the evidence summaries. Larger original/locked comparison scripts and logs are stored in the parent project's `workers_dgx/ML2REPO/` finalization folder because they depend on the private project snapshot. Portable checks are `bash scripts/check.sh`. These checks establish packaging/arithmetic integrity; full historical training, hardware-specific forwards and clinical validation remain outside this CPU verification.
