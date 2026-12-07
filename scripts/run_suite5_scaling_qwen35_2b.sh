#!/usr/bin/env bash
# Suite 5: Same-family scaling to Qwen/Qwen3.5-2B on NVIDIA L4 24GB.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

BATCH_SIZE="2" \
GRAD_ACCUM="8" \
METHOD="dendritic_swr,lora_replay,lora,ewc" \
MODEL_NAME="Qwen/Qwen3.5-2B" \
RESULTS_DIR="results_qwen35_2b" \
LOG_FILE="EXPERIMENT_LOG_qwen35_2b.md" \
  "${SCRIPT_DIR}/run_colab_l4_auto.sh" dendritic-swr-qwen35-2b
