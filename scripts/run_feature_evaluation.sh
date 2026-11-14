#!/usr/bin/env bash
# Invoke from repository root inside a CPU allocation with the venv activated.
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo 'Usage: bash scripts/run_feature_evaluation.sh DATASET_ROOT FROZEN_JSON NEW_OUTPUT' >&2
  exit 2
fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python scripts/tune_features.py --mode evaluate --dataset-root "$1" --frozen "$2" --output "$3" --sample-size 0
