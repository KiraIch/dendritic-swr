# `dendritic-swr`

**Two-Compartment Dendritic Gating + Sleep Sharp-Wave Ripple (SWR) Consolidation Continual Learner**

> 📄 **完整技術報告與實驗紀錄**：請參閱 [REPORT.md](REPORT.md)（含數學公式、元件消融、3-Seed t 檢定、高遺忘壓力基準與 `Qwen3.5-2B` 縮放結果）。  
> 📝 **論文骨架寫作指引**：請參閱 [PAPER_NOTES.md](PAPER_NOTES.md)（含嚴格證據邊界、章節結構、圖表規劃與完整超參數附錄）。

`dendritic-swr` prevents catastrophic forgetting in continual LLM fine-tuning by pairing a frozen pretrained backbone (`Qwen/Qwen2.5-0.5B`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`) with:
1. **Two-Compartment Pyramidal FFN (`src/models/dendritic_layer.py`)**: Frozen pretrained MLP + Rank-4 neocortical slow adapter + $K=8$ sparse Top-2 routed apical dendritic branches with bounded calcium coincidence gating.
2. **Hippocampal SWR Replay Buffer (`src/models/swr_buffer.py`)**: Dynamic surprisal-gated admission, CPU-offloaded episodic storage, prioritized replay, and 25% task-balanced reservoir retention.
3. **Stationary-Teacher Offline Sleep Consolidation (`src/models/consolidation.py`)**: Frozen pre-sleep slow-weight Teacher snapshot + KL distillation + clean CE anchor + L2 slow-weight anchor + saturated branch reset.

---

## Verified Benchmark Highlights (NVIDIA L4 24GB)

### 1. Multi-Seed Statistical Comparison (`Qwen/Qwen3.5-0.8B`, `FineWeb-Edu`, Seeds `42, 123, 2026`)

| Method | Avg Final PPL (mean ± std) | BWT NLL (mean ± std) | Forgetting % (mean ± std) | FWT NLL (mean ± std) | Paired t-test vs `dendritic_swr` |
| --- | ---: | ---: | ---: | ---: | --- |
| **`dendritic_swr`** | **16.2494 ± 0.1583** | **+0.0048 ± 0.0007** | **0.01% ± 0.01%** | **+0.0796 ± 0.0010** | - |
| `lora_replay` | 16.5456 ± 0.1742 | -0.0177 ± 0.0018 | 1.79% ± 0.18% | +0.0690 ± 0.0017 | `t=-15.10, p=0.0044` |
| `ewc` | 16.5485 ± 0.1624 | -0.0195 ± 0.0011 | 1.97% ± 0.11% | +0.0692 ± 0.0014 | `t=-41.45, p=0.0006` |
| `lora` | 16.5636 ± 0.2049 | -0.0194 ± 0.0031 | 1.96% ± 0.32% | +0.0683 ± 0.0016 | `t=-10.67, p=0.0087` |

### 2. High-Forgetting Stress Benchmark (`high_shift`: Code / Math / Med / Finance / JA / DE, `Qwen/Qwen3.5-0.8B`)

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr`** | 11.9317 | **-0.0456** | **4.97%** | **+0.0398** | 9.678 |
| `der` | **11.9064** | -0.0724 | 7.53% | +0.0025 | 8.583 |
| `lora_replay` | 12.2278 | -0.1117 | 11.86% | -0.0395 | 6.696 |
| `si` | 13.8479 | -0.3016 | 36.42% | -0.0579 | 6.224 |
| `ewc` | 14.1146 | -0.3219 | 39.56% | -0.0531 | 7.640 |
| `lora` | 14.2073 | -0.3289 | 40.28% | -0.0629 | 6.223 |
| `o_lora` | 14.7725 | -0.3734 | 47.34% | -0.0493 | 6.223 |

### 3. Same-Family Scaling (`Qwen/Qwen3.5-2B`, `FineWeb-Edu`, `seed=42`)

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr`** | **12.9294** | **+0.0063** | **0.00%** | **+0.0468** | 8.144 |
| `ewc` | 13.1028 | -0.0173 | 1.75% | +0.0387 | 6.902 |
| `lora_replay` | 13.1369 | -0.0163 | 1.65% | +0.0369 | 6.432 |
| `lora` | 13.1458 | -0.0195 | 1.98% | +0.0385 | 6.192 |

Full logs & ablations: [REPORT.md](REPORT.md) · [Suite 1 Ablations](EXPERIMENT_LOG_suite1_ablations.md) · [Suite 2 Baselines](EXPERIMENT_LOG_suite2_baselines.md) · [Suite 3 Multi-Seed](MULTISEED_SUMMARY_qwen35_0.8b.md) · [Suite 4 High-Shift](EXPERIMENT_LOG_suite4_high_shift.md) · [Suite 5 Qwen3.5-2B](EXPERIMENT_LOG_qwen35_2b.md).

---

## Quickstart

```bash
# Local CPU smoke test (all 15 methods + auto-resume + unit tests)
python3 tests/smoke_test.py

# Run individual L4 suites
./scripts/run_suite1_ablations_qwen35_0.8b.sh
./scripts/run_suite2_baselines_qwen35_0.8b.sh
./scripts/run_suite3_multiseed_qwen35_0.8b.sh
./scripts/run_suite4_high_shift_qwen35_0.8b.sh
./scripts/run_suite5_scaling_qwen35_2b.sh
```
