#!/usr/bin/env bash
# Train on one or more GPUs of this machine.
#
# Usage:
#   ./run.sh                          # ml-20m, mamba2-small, GPU 0
#   ./run.sh ml-20m mamba2-small      # explicit dataset + config
#   ./run.sh amzn-books hstu-small    # HSTU baseline
#   GPUS=0,1,2,3 ./run.sh             # multi-GPU (DDP, one process per GPU)
#   GPUS=4 PORT=12366 ./run.sh amzn-electronics mamba2-small
#
# Datasets: ml-20m, amzn-books, amzn-electronics, amzn-movies-tv, amzn-cds-vinyl
# Configs:  any <config>.gin under configs/<dataset>/, e.g. hstu-small,
#           hstu-large, hstu-huge, mamba2-small, hstu-loop-*.
#
# The Mamba2 configs need the optional deps from requirements.txt:
#   pip install einops && pip install mamba-ssm causal-conv1d --no-build-isolation
#
# Data must be preprocessed first: mkdir -p tmp && python3 preprocess_public_data.py

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

DATASET="${1:-ml-20m}"
CONFIG="${2:-mamba2-small}"
GPUS="${GPUS:-0}"
PORT="${PORT:-12365}"

GIN_FILE="configs/${DATASET}/${CONFIG}.gin"
if [[ ! -f "${GIN_FILE}" ]]; then
  echo "Config not found: ${GIN_FILE}" >&2
  exit 1
fi

DATA_FILE="tmp/${DATASET}/sequential_format.csv"
if [[ ! -f "${DATA_FILE}" ]]; then
  echo "Missing ${DATA_FILE}. Run: mkdir -p tmp && python3 preprocess_public_data.py" >&2
  exit 1
fi

LOG_DIR="logs/${DATASET}"
mkdir -p "${LOG_DIR}"

CUDA_VISIBLE_DEVICES="${GPUS}" python3 main.py \
  --gin_config_file="${GIN_FILE}" \
  --master_port="${PORT}" 2>&1 | tee "${LOG_DIR}/${CONFIG}.log"
