#!/usr/bin/env bash
# Suite 1: Component ablations + parameter-matched LoRA on Qwen/Qwen3.5-0.8B.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

METHOD="dendritic_no_sleep,dendritic_random_replay,lora_surprisal_replay,lora_kl_replay,dendritic_no_frozen_teacher,dendritic_no_ce_anchor,dendritic_no_l2_anchor,lora_param_matched" \
MODEL_NAME="Qwen/Qwen3.5-0.8B" \
RESULTS_DIR="results_suite1_ablations" \
LOG_FILE="EXPERIMENT_LOG_suite1_ablations.md" \
  "${SCRIPT_DIR}/run_colab_l4_auto.sh" dendritic-swr-suite1
