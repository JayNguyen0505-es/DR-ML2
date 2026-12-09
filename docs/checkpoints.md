# Private checkpoint locations

No weights are stored in this repository or bundle. On the original authorized research snapshot, paths below are relative to `DR_PROJECT_ROOT` unless marked ProjectDR2026. Set `DR_WEIGHTS_DIR` and copy/link only locally; never add these files to git.

| Local filename expected by configs | Original file | Purpose |
| --- | --- | --- |
| `stage1_best.pth` | `../ProjectDR2026/src/experiments/Stage1_Pretrain_B7_CBAM/stage1_best.pth` | Stage1 initializer for A and Paper Stage2 |
| `paper_best.pth` | `../ProjectDR2026/src/experiments/Stage2_Finetune_B7_CBAM/stage2_best_model.pth` | Historical Paper FP32 comparator |
| `A_best.pth` | `A_multisource/run/best.pth` | Historical A initializer for I |
| `I_best.pth` | `I_ms768/run/best.pth` | Historical I comparator/B7 initializer |
| `existing_I_packed.pth` | `FULLB/compact/runs/existing_I/best.pth` | Locked ITUNE I768single member |
| `existing_A_packed.pth` | `FULLB/compact/runs/existing_A/best.pth` | Locked ITUNE A600single member |
| `b7_packed.pth` | `FULLB/compact/runs/b7/best.pth` | Locked ITUNE B7512single and individual FULLB B7 |
| `dinov2_packed.pth` | `FULLB/compact/runs/dinov2/best.pth` | Locked ITUNE DINO518d4 member only |

Each member's exact checkpoint SHA256 is in `configs/itune_locked.json`; inference YAMLs verify it. Packed checkpoints contain `state` and metadata; historical Paper/A/I checkpoints are plain state dictionaries. Different serialized files can contain related weight tensors and still have different file hashes. Use the expected container/path rather than renaming a raw checkpoint as a packed one. B7 initialization additionally verifies the recorded raw I checkpoint SHA256 in `configs/b7.yaml`.

For freshly retrained models, point configs at new artifacts and record new identities in a separately named experiment. Do not overwrite or silently revise the historical lock to make a new checkpoint appear locked. Inference should produce the four member CSVs using their own preprocessing/view policies before the single immutable policy is applied. Source calibration replay needs the original source scores or matching source forwards, not external labels.
