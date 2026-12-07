#!/usr/bin/env bash
# Suite 4: High-forgetting stress benchmark (code/math/medical/finance/ja/de) on Qwen/Qwen3.5-0.8B.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

BENCHMARK="high_shift" \
SAMPLES_PER_TASK="1000" \
METHOD="dendritic_swr,lora_replay,lora,ewc,o_lora,der,si" \
MODEL_NAME="Qwen/Qwen3.5-0.8B" \
RESULTS_DIR="results_suite4_high_shift" \
LOG_FILE="EXPERIMENT_LOG_suite4_high_shift.md" \
  "${SCRIPT_DIR}/run_colab_l4_auto.sh" dendritic-swr-suite4
