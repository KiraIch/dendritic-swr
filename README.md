# `dendritic-swr`

**Two-Compartment Dendritic Gating + Sleep Sharp-Wave Ripple (SWR) Consolidation Continual Learner**

> 📄 **完整技術報告與實驗紀錄**：請參閱 [REPORT.md](REPORT.md)（含架構數學公式、v1→v2 診斷消融、跨尺度縮放分析與完整 L4 執行履歷）。

`dendritic-swr` prevents catastrophic forgetting in continual LLM fine-tuning by pairing a frozen pretrained backbone (`Qwen/Qwen2.5-0.5B` or `Qwen/Qwen3.5-0.8B`) with:
1. **Two-Compartment Pyramidal FFN (`src/models/dendritic_layer.py`)**:
   - **Basal Pathway**: Frozen pretrained MLP + Rank-4 neocortical slow-weight adapter.
   - **Apical Pathway**: $K=8$ sparse Top-2 routed dendritic branches driven by strictly causal contextual expectations, modulated via bounded calcium coincidence gating: $\mathbf{h}_{\text{neo}} \odot (1 + \alpha \tanh(\mathbf{h}_{\text{apical}}))$.
2. **Hippocampal SWR Replay Buffer (`src/models/swr_buffer.py`)**:
   - Dynamic surprisal-gated admission, CPU-offloaded episodic storage, prioritized replay, and cross-task reservoir retention (`25%`).
3. **Stationary-Teacher Offline Sleep Consolidation (`src/models/consolidation.py`)**:
   - Captures a stationary snapshot of pre-sleep neocortical slow weights for the dendritic Teacher, distills wake knowledge into the slow adapter via KL divergence + clean CE anchor + L2 slow-weight anchor, resets saturated apical branches, and prunes the SWR buffer to a balanced cross-task reservoir.

---

## Verified Benchmark Results (NVIDIA L4 24GB)

Evaluated on a 6-domain continual stream from `HuggingFaceFW/fineweb-edu` (`physics_astronomy`, `biology_medicine`, `computer_science`, `history_humanities`, `mathematics`, `economics_law`; 2,000 samples/domain, `seq_len=256`, `bfloat16` AMP + TF32, `seed=42`).

### 1. `Qwen/Qwen2.5-0.5B`

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | BWT (PPL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr` (v2)** | **14.4958** | **+0.0019** | **+0.0285** | **0.00%** | +0.0010 | 7.154 |
| `dendritic_swr` (v1 ablation) | 27.3674 | +2.3665* | +4085.18* | 11.33% | -2.7917 | 5.852 |
| `lora` (Standard LoRA) | 14.5063 | -0.0105 | -0.1522 | 1.06% | +0.0006 | 3.986 |
| `ewc` (LoRA + EWC) | 14.5019 | -0.0107 | -0.1547 | 1.08% | **+0.0012** | 4.855 |

<sub>*v1 ablation lacked the stationary Teacher snapshot, clean CE anchor, and L2 slow-weight anchor, causing Teacher-Student co-drift during Task 1 sleep consolidation. See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) and [EXPERIMENT_LOG_v1.md](EXPERIMENT_LOG_v1.md).</sub>

### 2. `Qwen/Qwen3.5-0.8B`

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | BWT (PPL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr` (v2)** | **16.1949** | **+0.0052** | **+0.0851** | **0.00%** | **+0.0785** | 11.156 |
| `lora_replay` (LoRA + 25% Replay) | 16.4520 | -0.0157 | -0.2521 | 1.59% | +0.0672 | 6.696 |
| `lora` (Standard LoRA) | 16.4675 | -0.0170 | -0.2772 | 1.72% | +0.0665 | 6.221 |
| `ewc` (LoRA + EWC) | 16.4796 | -0.0184 | -0.2993 | 1.86% | +0.0679 | 7.639 |

<sub>Scaling from 0.5B to 0.8B widens `dendritic_swr`'s lead over LoRA/EWC from `-0.01` to `-0.27` PPL while maintaining `0.00%` forgetting and leading all methods on both BWT and FWT. Adding matched-budget `lora_replay` accounts for only ~6% of the PPL improvement over `lora` (`16.4675 -> 16.4520`) and still suffers `1.59%` forgetting, isolating ~94% of the gain (`16.4520 -> 16.1949`, `0.00%` forgetting) to two-compartment dendritic gating + surprisal-gated SWR + stationary-teacher distillation. See [EXPERIMENT_LOG_qwen35_0.8b.md](EXPERIMENT_LOG_qwen35_0.8b.md) and [EXPERIMENT_LOG_qwen35_0.8b_lora_replay.md](EXPERIMENT_LOG_qwen35_0.8b_lora_replay.md).</sub>

---

## Quickstart

### 1. Local CPU Smoke Test
```bash
python3 tests/smoke_test.py
```

### 2. Run on Colab L4 (`Qwen/Qwen2.5-0.5B`)
```bash
./scripts/run_colab_l4_auto.sh
```

### 3. Run on Colab L4 (`Qwen/Qwen3.5-0.8B`)
```bash
./scripts/run_qwen35_0.8b_l4.sh
```
Results and logs are saved to `results_qwen35_0.8b/` and `EXPERIMENT_LOG_qwen35_0.8b.md`.

### 4. Run `LoRA + Random Replay` Ablation (`Qwen/Qwen3.5-0.8B`)
```bash
./scripts/run_lora_replay_qwen35_l4.sh
```
Results and logs are saved to `results_qwen35_0.8b_lora_replay/` and `EXPERIMENT_LOG_qwen35_0.8b_lora_replay.md`.
