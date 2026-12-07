# `dendritic-swr` Experiment Log

- **Generated**: 2026-12-07 09:12:23 UTC
- **Backbone Model**: `Qwen/Qwen3.5-0.8B`
- **Benchmark**: `HuggingFaceFW/fineweb-edu` (6 domains × 2000 samples/domain)
- **Seed**: `42`

## 1. Overall Continual Learning Comparison

| Method | Avg Final PPL | BWT (NLL, ↑ better) | BWT (PPL) | Forgetting Rate (%) | FWT (NLL, ↑ better) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lora_replay` | 16.4520 | -0.0157 | -0.2521 | 1.59% | +0.0672 | 6.696 |

## 2. Sleep SWR Consolidation Telemetry (`dendritic_swr`)

_No sleep consolidation events recorded._

## 3. Per-Task Perplexity Matrices ($6 \times 6$)

### `lora_replay`

| After Task | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task 0 | 16.2617 | 14.0098 | 17.8030 | 18.4359 | 15.9999 | 16.2906 |
| Task 1 | 16.5485 | 13.7946 | 17.9113 | 18.2968 | 16.0655 | 16.2089 |
| Task 2 | 16.6328 | 14.0514 | 17.6046 | 18.3036 | 16.0491 | 16.2482 |
| Task 3 | 16.6864 | 14.0093 | 17.7904 | 17.9763 | 16.0679 | 16.1651 |
| Task 4 | 16.7017 | 14.1181 | 17.8218 | 18.2854 | 15.7656 | 16.2886 |
| Task 5 | 16.7119 | 14.0766 | 17.7856 | 18.1098 | 15.9792 | 16.0488 |

## 4. Saved Artifacts Verification

- `results_qwen35_0.8b_lora_replay/best.pt`: 4,278,237 bytes
- `results_qwen35_0.8b_lora_replay/final_results.json`: 2,402 bytes
- `results_qwen35_0.8b_lora_replay/metrics.jsonl`: 5,087 bytes
- `results_qwen35_0.8b_lora_replay/train.log`: 4,923 bytes
