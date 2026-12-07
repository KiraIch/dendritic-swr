#!/usr/bin/env bash
# Fully automated, isolated Colab L4 runner with allocation retries, artifact download,
# mandatory session termination, and EXPERIMENT_LOG generation.

set -euo pipefail

COLAB_CFG="/tmp/colab_dendritic_swr.json"
SESSION_NAME="${1:-dendritic-swr-l4}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B}"
METHOD="${METHOD:-all}"
BENCHMARK="${BENCHMARK:-fineweb_edu}"
SAMPLES_PER_TASK="${SAMPLES_PER_TASK:-2000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SEED="${SEED:-42}"
RESULTS_DIR="${RESULTS_DIR:-results}"
LOG_FILE="${LOG_FILE:-EXPERIMENT_LOG.md}"
MAX_RETRIES=10
RETRY_WAIT=30

cleanup() {
  echo "[Cleanup] Stopping Colab session ${SESSION_NAME}..."
  colab --config "${COLAB_CFG}" stop -s "${SESSION_NAME}" || true
  colab --config "${COLAB_CFG}" sessions || true
}
trap cleanup EXIT

echo "[1/5] Packing repository source code..."
tar -czf /tmp/dendritic-swr.tar.gz --exclude='__pycache__' --exclude='*.pyc' src train.py eval.py pyproject.toml requirements.txt scripts

echo "[2/5] Provisioning Colab L4 GPU session '${SESSION_NAME}' for ${MODEL_NAME} (up to ${MAX_RETRIES} attempts)..."
provisioned=0
for attempt in $(seq 1 "${MAX_RETRIES}"); do
  echo "  -> Allocation attempt ${attempt}/${MAX_RETRIES}..."
  if colab --config "${COLAB_CFG}" new -s "${SESSION_NAME}" --gpu L4; then
    provisioned=1
    break
  fi
  if [[ "${attempt}" -lt "${MAX_RETRIES}" ]]; then
    echo "  -> Allocation refused; waiting ${RETRY_WAIT}s before retry..."
    sleep "${RETRY_WAIT}"
  fi
done

if [[ "${provisioned}" -ne 1 ]]; then
  echo "[Error] Failed to allocate L4 GPU after ${MAX_RETRIES} attempts."
  exit 1
fi

echo "[3/5] Uploading repository tarball..."
colab --config "${COLAB_CFG}" upload -s "${SESSION_NAME}" /tmp/dendritic-swr.tar.gz /content/dendritic-swr.tar.gz

echo "[4/5] Running full training & evaluation on L4 (--timeout 14400)..."
colab --config "${COLAB_CFG}" exec -s "${SESSION_NAME}" -f scripts/colab_remote_runner.py \
  --env "MODEL_NAME=${MODEL_NAME}" \
  --env "METHOD=${METHOD}" \
  --env "BENCHMARK=${BENCHMARK}" \
  --env "SAMPLES_PER_TASK=${SAMPLES_PER_TASK}" \
  --env "BATCH_SIZE=${BATCH_SIZE}" \
  --env "GRAD_ACCUM=${GRAD_ACCUM}" \
  --env "SEED=${SEED}" \
  --timeout 14400

echo "[5/5] Downloading results into ./${RESULTS_DIR}/..."
mkdir -p "${RESULTS_DIR}"
colab --config "${COLAB_CFG}" download -s "${SESSION_NAME}" /content/dendritic_swr_ckpt/final_results.json "${RESULTS_DIR}/final_results.json"
colab --config "${COLAB_CFG}" download -s "${SESSION_NAME}" /content/dendritic_swr_ckpt/best.pt "${RESULTS_DIR}/best.pt"
colab --config "${COLAB_CFG}" download -s "${SESSION_NAME}" /content/dendritic_swr_ckpt/metrics.jsonl "${RESULTS_DIR}/metrics.jsonl"
colab --config "${COLAB_CFG}" download -s "${SESSION_NAME}" /content/dendritic_swr_ckpt/train.log "${RESULTS_DIR}/train.log"

test -s "${RESULTS_DIR}/best.pt" && test -s "${RESULTS_DIR}/final_results.json"
echo "[Done] Verified ${RESULTS_DIR}/best.pt and ${RESULTS_DIR}/final_results.json."

python3 scripts/generate_experiment_log.py --results_dir "${RESULTS_DIR}" --output "${LOG_FILE}"
echo "[Done] Generated ${LOG_FILE}."
