#!/usr/bin/env bash
# Launch isolated Colab L4 continual learning benchmark for Qwen/Qwen3.5-0.8B.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODEL_NAME="Qwen/Qwen3.5-0.8B" \
RESULTS_DIR="results_qwen35_0.8b" \
LOG_FILE="EXPERIMENT_LOG_qwen35_0.8b.md" \
  "${SCRIPT_DIR}/run_colab_l4_auto.sh" dendritic-swr-qwen35-l4
