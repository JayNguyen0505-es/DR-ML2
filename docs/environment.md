# Environment and execution

The completed A/I/FULLB/ITUNE jobs used Linux aarch64 on DGX Spark. The available research environment reports Python 3.12.3, PyTorch2.13.0+cu130, torchvision0.28.0, timm1.0.28, NumPy2.5.2, pandas3.1.1, SciPy1.18.0, scikit-learn1.9.0, Albumentations2.0.8 and imported OpenCV4.13.0. `requirements.txt` records these observed distribution versions; it does not claim every earlier Paper training job ran this exact environment. The original ProjectDR2026 requirements instead list torch2.12.1/timm1.0.27 and are not a recovered historical lock.

The shared environment has both `opencv-python5.0.0.93` and `opencv-python-headless4.13.0.92` distribution metadata, but imports cv2 version4.13.0. Use only the pinned headless4.13 wheel in a fresh environment to avoid ambiguous namespace ownership.

Install a PyTorch build appropriate to the platform before this project. A CUDA13 build for aarch64 is not a macOS wheel. The user's Mac can run aggregate checks and tiny CPU smoke tests with a compatible CPU PyTorch build; exact FP32/BF16 network-score reproduction remains tied to the recorded Linux runtime. Do not silently claim binary-equivalent results after changing package versions. If a pinned research version is unavailable from the chosen package index, use the matching approved wheel source/environment rather than treating a resolver fallback as an exact reproduction.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -e . --no-deps
bash scripts/check.sh
```

No CUDA device is needed for these checks. `check.sh` sets CUDA visibility empty, disables Albumentations update checks, keeps temporary/cache files under ignored `artifacts/`, and limits numerical threads to two. The synthetic model is deliberately tiny and not an EfficientNet benchmark. Unit tests cover grading metrics, exact boundary decoding, release-exam aggregation, paired-bootstrap determinism, tied AUCs, source sampling, committed sampler resumption and single BN-stat update during activation recomputation.

All YAML paths are relative or environment-expanded. Set `DR_DATA_ROOT` to the licensed raw root containing `APTOS/`, `EyePACS/`, `FGADR/`; set `DR_WEIGHTS_DIR` to a private weight folder. `DR_PROJECT_ROOT` is needed only when importing the historical audit/manifests from the complete research snapshot. Do not commit local root mappings or data artifacts.

For any future GPU execution on the shared DGX, use the central queue wrapper:

```sh
export DR_PROJECT_ROOT="$(pwd)/.."
export GPU_RUN_SH="$DR_PROJECT_ROOT/workers_dgx/gpu_run.sh"
# Change device: cpu to device: cuda in a private config copy.
setsid nohup bash scripts/gpu_stage.sh heavy ml2-a python -B scripts/run_job.py --stage a --config artifacts/a_gpu.yaml --report artifacts/a_run_report.json > artifacts/a_run.log 2>&1 < /dev/null &
```

The wrapper applies its queue,≥24GiB MemAvailable gate, `nice -n10` and40G heavy/14G light cgroup caps. The package additionally checks existing project NVIDIA-fd processes and sets the configured PyTorch allocator fraction before CUDA initialization. Grader training is heavy; inference is light. No batch-size probing is included. DataLoader workers never exceed six; datasets have no unbounded RAM image cache. Use the saved completed microbatches, not the largest batch that fits. CPU jobs should remain under about8GiB. This repository's packaging/verification performed CPU work only and started no service or GPU job.

The runner writes a success/failure JSON report automatically and touches `JOB_DONE` only after success. A/I and Paper restart at completed epoch boundaries; FULLB commits effective-batch boundaries every25 updates; inference commits32 images; ITUNE selection commits outer-fold results. Resumption verifies available config/input identities. Interruptions can repeat uncommitted work; original training augmentation RNG/version limitations still apply. Long jobs should run detached and be finalized from their markers, not monitored interactively.
