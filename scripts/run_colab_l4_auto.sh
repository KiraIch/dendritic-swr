#!/usr/bin/env bash
# Fully automated, isolated Colab L4 runner with per-method execution, incremental local saves,
# auto-skip on resume, mandatory session termination, and EXPERIMENT_LOG generation.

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

if [[ "${METHOD}" == "all" ]]; then
  METHOD_LIST="dendritic_swr,lora,ewc"
else
  METHOD_LIST="${METHOD}"
fi

IFS=',' read -r -a METHODS_ARR <<< "${METHOD_LIST}"
mkdir -p "${RESULTS_DIR}/per_method"

PENDING_METHODS=()
for m in "${METHODS_ARR[@]}"; do
  m="$(echo "${m}" | xargs)"
  [[ -z "${m}" ]] && continue
  if [[ -s "${RESULTS_DIR}/per_method/${m}_final_results.json" ]]; then
    echo "[Skip] Method '${m}' already saved in ${RESULTS_DIR}/per_method/${m}_final_results.json"
  else
    PENDING_METHODS+=("${m}")
  fi
done

cleanup() {
  echo "[Cleanup] Stopping Colab session ${SESSION_NAME}..."
  colab --config "${COLAB_CFG}" stop -s "${SESSION_NAME}" || true
  colab --config "${COLAB_CFG}" sessions || true
}

if [[ ${#PENDING_METHODS[@]} -gt 0 ]]; then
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

  run_exec_with_retry() {
    local max_exec_retries=3
    local attempt=1
    while [[ ${attempt} -le ${max_exec_retries} ]]; do
      if "$@"; then
        return 0
      fi
      if [[ ${attempt} -lt ${max_exec_retries} ]]; then
        echo "  -> [Warn] colab exec failed (attempt ${attempt}/${max_exec_retries}); retrying in 5s..."
        sleep 5
      fi
      attempt=$((attempt + 1))
    done
    return 1
  }

  echo "[3/5] Uploading repository tarball & running remote setup..."
  colab --config "${COLAB_CFG}" upload -s "${SESSION_NAME}" /tmp/dendritic-swr.tar.gz /content/dendritic-swr.tar.gz
  run_exec_with_retry colab --config "${COLAB_CFG}" exec -s "${SESSION_NAME}" -f scripts/colab_remote_runner.py --env "PHASE=setup" --timeout 600
  sleep 3

  echo "[4/5] Running ${#PENDING_METHODS[@]} pending method(s) one-by-one on L4..."
  for m in "${PENDING_METHODS[@]}"; do
    echo "  -> Executing method '${m}' @ ${MODEL_NAME} (${BENCHMARK}, seed=${SEED})..."
    run_exec_with_retry colab --config "${COLAB_CFG}" exec -s "${SESSION_NAME}" -f scripts/colab_remote_runner.py \
      --env "PHASE=run" \
      --env "MODEL_NAME=${MODEL_NAME}" \
      --env "METHOD=${m}" \
      --env "BENCHMARK=${BENCHMARK}" \
      --env "SAMPLES_PER_TASK=${SAMPLES_PER_TASK}" \
      --env "BATCH_SIZE=${BATCH_SIZE}" \
      --env "GRAD_ACCUM=${GRAD_ACCUM}" \
      --env "SEED=${SEED}" \
      --timeout 3600
    sleep 3

    echo "  -> Downloading '${m}' artifacts immediately to ${RESULTS_DIR}/per_method/..."
    colab --config "${COLAB_CFG}" download -s "${SESSION_NAME}" /content/dendritic_swr_ckpt/final_results.json "${RESULTS_DIR}/per_method/${m}_final_results.json"
    colab --config "${COLAB_CFG}" download -s "${SESSION_NAME}" /content/dendritic_swr_ckpt/metrics.jsonl "${RESULTS_DIR}/per_method/${m}_metrics.jsonl"
    colab --config "${COLAB_CFG}" download -s "${SESSION_NAME}" /content/dendritic_swr_ckpt/train.log "${RESULTS_DIR}/per_method/${m}_train.log"
    colab --config "${COLAB_CFG}" download -s "${SESSION_NAME}" /content/dendritic_swr_ckpt/best.pt "${RESULTS_DIR}/per_method/${m}_best.pt" || echo "  -> [Warn] ${m}_best.pt download timed out; JSON/logs already saved."
    test -s "${RESULTS_DIR}/per_method/${m}_final_results.json"
  done
else
  echo "[Skip] All methods already completed locally in ${RESULTS_DIR}/per_method/."
fi

echo "[5/5] Merging suite results and generating ${LOG_FILE}..."
python3 scripts/merge_suite_results.py --results_dir "${RESULTS_DIR}"
test -s "${RESULTS_DIR}/final_results.json"

python3 scripts/generate_experiment_log.py --results_dir "${RESULTS_DIR}" --output "${LOG_FILE}"
echo "[Done] Generated ${LOG_FILE}."
