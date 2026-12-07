#!/usr/bin/env bash
# Suite 3: Multi-seed runs (seed=123 and seed=2026) + statistical summary on Qwen/Qwen3.5-0.8B.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

for s in 123 2026; do
  SEED="${s}" \
  METHOD="dendritic_swr,lora_replay,lora,ewc" \
  MODEL_NAME="Qwen/Qwen3.5-0.8B" \
  RESULTS_DIR="results_qwen35_0.8b_s${s}" \
  LOG_FILE="EXPERIMENT_LOG_qwen35_0.8b_s${s}.md" \
    "${SCRIPT_DIR}/run_colab_l4_auto.sh" "dendritic-swr-s${s}"
done

python3 scripts/analyze_multiseed.py \
  --inputs results_qwen35_0.8b/final_results.json results_qwen35_0.8b_lora_replay/final_results.json results_qwen35_0.8b_s123/final_results.json results_qwen35_0.8b_s2026/final_results.json \
  --output MULTISEED_SUMMARY_qwen35_0.8b.md
