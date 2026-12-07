# AGENTS.md - Antigravity Multi-Agent & Colab L4 Execution Protocol

## 1. Agent Role Assignment & Routing (Antigravity Architecture)
- **Orchestrator & Reviewer (`Gemini 4 Neon`, Medium Reasoning)**:
  - Owns architectural decomposition, task DAG scheduling, and gatekeeping.
  - MUST audit core PyTorch module math/tensor shapes and `train.py` Google Drive persistence/cleanup traps BEFORE any cloud GPU execution.
  - Diagnoses loss divergence, NaN gradients, or OOM errors if encountered during Colab runs.
- **Primary Executor & CLI Operator (`Gemini 4 Hydrogen`)**:
  - Executes all high-throughput code scaffolding, dataset preprocessing, local unit/smoke tests, `google-colab-cli` commands, log polling, and git commits.
  - Reports structured milestone artifacts (`HANDOFF.md` / JSON summaries) back to `Gemini 4 Neon` at each phase gate.

## 2. Google Colab CLI & L4 GPU Execution Rules (Strict Resource Governance)
All heavy model training MUST run remotely via `google-colab-cli` targeting an **NVIDIA L4 GPU (24GB VRAM)** runtime.

### Mandatory Lifecycle Rules:
1. **Google Drive Persistence Only**:
   - At the very start of `train.py`, mount Google Drive and set the root artifact directory to:
     `/content/drive/MyDrive/research_checkpoints/dendritic-swr/`
   - **FORBIDDEN**: Never store checkpoints, metrics, or final weights solely on ephemeral Colab local storage (`/content/` or `/tmp/`).
   - Save `latest.pt`, `best.pt`, `metrics.jsonl`, and `train.log` directly to Google Drive every `save_steps=200` using **atomic writes** (`torch.save(..., tmp_path)` followed by `os.replace(tmp_path, target_path)`).
2. **Seamless Auto-Resume**:
   - `train.py` must automatically check `/content/drive/MyDrive/research_checkpoints/dendritic-swr/latest.pt` upon startup. If found, restore model weights, dendritic gate states, hippocampal SWR buffer, optimizer, scheduler, and step/task counters without manual intervention.
3. **Custom Timeout Override**:
   - Always pass an explicit `--timeout` flag to `google-colab-cli` (e.g., `--timeout 14400` for 4 hours) so training runs are never prematurely killed by short default command timeouts.
4. **Mandatory Session Termination (Zero Idle Drain)**:
   - Wrap the entire training and evaluation entry point in a Python `try ... finally:` block AND chain shell cleanup (`; colab stop -s <session_name> || true`).
   - Immediately upon completion, unrecoverable failure, or timeout:
     1. Verify that `best.pt` and `final_results.json` exist and are non-empty on Google Drive.
     2. Execute `colab stop -s <session_name>` (and verify via `colab sessions`) to destroy the L4 runtime immediately so zero Compute Units are wasted.

## 3. PyTorch & L4 Hardware Optimization Standards
- Default precision: `torch.bfloat16` (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`).
- Enable `torch.backends.cuda.matmul.allow_tf32 = True` for maximum L4 Tensor Core throughput.
- Deterministic seeding (`seed=42`) and structured JSONL logging for automated ablation comparison.