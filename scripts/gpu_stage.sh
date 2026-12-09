#!/usr/bin/env bash
set -euo pipefail
: "${GPU_RUN_SH:?Set GPU_RUN_SH to the shared project gpu_run.sh}"
: "${DR_PROJECT_ROOT:?Set DR_PROJECT_ROOT to the shared project root}"
class=$1
name=$2
shift 2
exec "$GPU_RUN_SH" "$class" "$name" env DR_ML2_GPU_WRAPPED=1 "$@"
