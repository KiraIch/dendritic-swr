#!/usr/bin/env bash
# Remote Colab L4 GPU execution script with explicit 4h timeout and zero-idle-drain cleanup.

set -euo pipefail

SESSION_NAME="${1:-dendritic-swr}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B}"
DRIVE_DIR="/content/drive/MyDrive/research_checkpoints/dendritic-swr"

cleanup() {
  echo "[Cleanup] Stopping Colab session ${SESSION_NAME}..."
  colab stop -s "${SESSION_NAME}" || true
  colab sessions || true
}
trap cleanup EXIT

echo "[1/5] Provisioning Colab L4 GPU session '${SESSION_NAME}'..."
colab new -s "${SESSION_NAME}" --gpu L4

echo "[2/5] Mounting Google Drive at /content/drive..."
colab drivemount -s "${SESSION_NAME}" /content/drive

echo "[3/5] Uploading repository to /content/dendritic-swr..."
tar -czf /tmp/dendritic-swr.tar.gz --exclude='__pycache__' --exclude='*.pyc' src train.py eval.py pyproject.toml requirements.txt scripts
colab upload -s "${SESSION_NAME}" /tmp/dendritic-swr.tar.gz /content/dendritic-swr.tar.gz
colab exec -s "${SESSION_NAME}" --timeout 300 <<'EOF'
%%bash
mkdir -p /content/dendritic-swr
tar -xzf /content/dendritic-swr.tar.gz -C /content/dendritic-swr
rm -f /content/dendritic-swr.tar.gz
EOF

echo "[4/5] Installing Python dependencies..."
colab install -s "${SESSION_NAME}" -r requirements.txt

echo "[5/5] Launching training & continual evaluation (--timeout 14400)..."
colab exec -s "${SESSION_NAME}" --timeout 14400 <<EOF
%%bash
set -euo pipefail
cd /content/dendritic-swr
mkdir -p "${DRIVE_DIR}"
python3 train.py \
  --method all \
  --model_name "${MODEL_NAME}" \
  --checkpoint_dir "${DRIVE_DIR}" \
  --num_tasks 6 \
  --samples_per_task 2000 \
  --save_steps 200 \
  --sleep_steps 50 \
  --batch_size 4 \
  --grad_accum 4 \
  --seq_len 256 \
  --seed 42
test -s "${DRIVE_DIR}/best.pt" && test -s "${DRIVE_DIR}/final_results.json"
echo "[Done] Verified best.pt and final_results.json on Google Drive."
EOF
