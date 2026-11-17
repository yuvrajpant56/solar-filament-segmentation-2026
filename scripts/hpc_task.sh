#!/usr/bin/env bash
# Optional single-task command on Linux, from the project root with venv active.
set -euo pipefail
if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
 echo 'Usage: bash scripts/hpc_task.sh DATASET PLAN RUNS_ROOT TASK_ID [FROZEN_JSON]' >&2
 exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
if [ "$#" -eq 5 ]; then
 python scripts/experiment.py run --dataset-root "$1" --plan "$2" --output "$3/task_$4" --task-id "$4" --phase evaluation --frozen "$5"
else
 python scripts/experiment.py run --dataset-root "$1" --plan "$2" --output "$3/task_$4" --task-id "$4"
fi
