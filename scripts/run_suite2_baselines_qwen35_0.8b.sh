#!/usr/bin/env bash
# Suite 2: Recent CL baselines (O-LoRA, DER++, Synaptic Intelligence) on Qwen/Qwen3.5-0.8B.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

METHOD="o_lora,der,si" \
MODEL_NAME="Qwen/Qwen3.5-0.8B" \
RESULTS_DIR="results_suite2_baselines" \
LOG_FILE="EXPERIMENT_LOG_suite2_baselines.md" \
  "${SCRIPT_DIR}/run_colab_l4_auto.sh" dendritic-swr-suite2
