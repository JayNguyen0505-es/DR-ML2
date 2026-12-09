#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts/tmp artifacts/black
export TMPDIR="$PWD/artifacts/tmp"
export BLACK_CACHE_DIR="$PWD/artifacts/black"
export CUDA_VISIBLE_DEVICES=''
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -B -m pytest -q --basetemp=artifacts/pytest_tmp
python -B scripts/smoke_cpu.py
python -B scripts/check_results.py
python -B -m ruff check src scripts tests
python -B -m black --check src scripts tests
