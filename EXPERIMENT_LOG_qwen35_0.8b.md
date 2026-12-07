# `dendritic-swr` Experiment Log

- **Generated**: 2026-12-07 03:55:39 UTC
- **Backbone Model**: `Qwen/Qwen3.5-0.8B`
- **Benchmark**: `HuggingFaceFW/fineweb-edu` (6 domains × 2000 samples/domain)
- **Seed**: `42`

## 1. Overall Continual Learning Comparison

| Method | Avg Final PPL | BWT (NLL, ↑ better) | BWT (PPL) | Forgetting Rate (%) | FWT (NLL, ↑ better) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dendritic_swr` | 16.1949 | +0.0052 | +0.0851 | 0.00% | +0.0785 | 11.156 |
| `lora` | 16.4675 | -0.0170 | -0.2772 | 1.72% | +0.0665 | 6.221 |
| `ewc` | 16.4796 | -0.0184 | -0.2993 | 1.86% | +0.0679 | 7.639 |

## 2. Sleep SWR Consolidation Telemetry (`dendritic_swr`)

| Task | Domain | KL Start | KL End | Steps Run | Branches Reset | Episodes Cleared |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `physics_astronomy` | 0.0903 | 0.0131 | 50 | 64 | 384 |
| 1 | `biology_medicine` | 0.0216 | 0.0105 | 25 | 73 | 384 |
| 2 | `computer_science` | 0.0117 | 0.0104 | 12 | 67 | 386 |
| 3 | `history_humanities` | 0.0105 | 0.0076 | 12 | 78 | 384 |
| 4 | `mathematics` | 0.0125 | 0.0087 | 13 | 84 | 387 |
| 5 | `economics_law` | 0.0105 | 0.0080 | 12 | 79 | 386 |

## 3. Per-Task Perplexity Matrices ($6 \times 6$)

### `dendritic_swr`

| After Task | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task 0 | 16.6022 | 14.0876 | 17.9135 | 18.3269 | 16.0711 | 16.3116 |
| Task 1 | 16.3623 | 13.8466 | 17.7112 | 18.0815 | 15.8722 | 16.0649 |
| Task 2 | 16.3122 | 13.8388 | 17.5915 | 18.0623 | 15.8100 | 16.0128 |
| Task 3 | 16.3121 | 13.8346 | 17.5975 | 17.9370 | 15.7855 | 15.9653 |
| Task 4 | 16.3170 | 13.8440 | 17.5970 | 17.9251 | 15.7333 | 15.9705 |
| Task 5 | 16.2961 | 13.8070 | 17.5625 | 17.9001 | 15.7196 | 15.8842 |

### `lora`

| After Task | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task 0 | 16.2570 | 13.9791 | 17.8486 | 18.3684 | 16.0107 | 16.3158 |
| Task 1 | 16.5646 | 13.8542 | 18.0035 | 18.3699 | 16.1796 | 16.2382 |
| Task 2 | 16.5773 | 14.0939 | 17.5937 | 18.2994 | 15.9986 | 16.2384 |
| Task 3 | 16.7347 | 14.0867 | 17.8526 | 17.9775 | 16.0709 | 16.2118 |
| Task 4 | 16.7205 | 14.1421 | 17.7934 | 18.2649 | 15.7580 | 16.3062 |
| Task 5 | 16.7056 | 14.0687 | 17.8356 | 18.1727 | 16.0437 | 15.9787 |

### `ewc`

| After Task | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task 0 | 16.2851 | 14.0070 | 17.7671 | 18.3841 | 16.0298 | 16.3059 |
| Task 1 | 16.5614 | 13.8190 | 17.8878 | 18.2558 | 16.0828 | 16.2036 |
| Task 2 | 16.6579 | 14.0855 | 17.5449 | 18.2690 | 16.0416 | 16.2694 |
| Task 3 | 16.7090 | 14.0270 | 17.7982 | 17.9420 | 16.0474 | 16.1223 |
| Task 4 | 16.6453 | 14.1202 | 17.8588 | 18.3127 | 15.7593 | 16.3099 |
| Task 5 | 16.7574 | 14.0732 | 17.8456 | 18.1320 | 16.0385 | 16.0311 |

## 4. Saved Artifacts Verification

- `results_qwen35_0.8b/best.pt`: 54,147,725 bytes
- `results_qwen35_0.8b/final_results.json`: 6,517 bytes
- `results_qwen35_0.8b/metrics.jsonl`: 11,985 bytes
- `results_qwen35_0.8b/train.log`: 10,745 bytes
