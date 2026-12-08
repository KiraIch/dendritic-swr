# `dendritic-swr` Experiment Log

- **Generated**: 2026-12-08 02:28:43 UTC
- **Backbone Model**: `Qwen/Qwen3.5-0.8B`
- **Benchmark**: `fineweb_edu` (6 tasks × 2000 samples/task)
- **Seed**: `42`

## 1. Overall Continual Learning Comparison

| Method | Avg Final PPL | BWT (NLL, ↑ better) | BWT (PPL) | Forgetting Rate (%) | FWT (NLL, ↑ better) | Peak VRAM (GB) | Wall-Clock (s) | Eval Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `o_lora` | 16.4377 | -0.0179 | -0.2892 | 1.81% | +0.0690 | 6.223 | 1037.3 | 196,608 |
| `der` | 16.2727 | -0.0127 | -0.2022 | 1.28% | +0.0791 | 8.584 | 946.0 | 196,608 |
| `si` | 16.2706 | -0.0102 | -0.1624 | 1.03% | +0.0737 | 6.224 | 826.9 | 196,608 |

## 2. Sleep SWR Consolidation Telemetry (`dendritic_swr`)

_No sleep consolidation events recorded._

## 3. Per-Task Perplexity Matrices ($6 \times 6$)

### `der`

| After Task | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task 0 | 16.1009 | 13.8732 | 17.6270 | 18.1960 | 15.8328 | 16.1242 |
| Task 1 | 16.2893 | 13.6966 | 17.6828 | 18.0895 | 15.8690 | 16.0484 |
| Task 2 | 16.3570 | 13.8790 | 17.4368 | 18.0932 | 15.8618 | 16.0737 |
| Task 3 | 16.4051 | 13.8372 | 17.5869 | 17.8687 | 15.8390 | 15.9892 |
| Task 4 | 16.4648 | 13.9515 | 17.6411 | 18.0742 | 15.6110 | 16.1177 |
| Task 5 | 16.4327 | 13.9177 | 17.6092 | 17.9584 | 15.8069 | 15.9111 |

### `o_lora`

| After Task | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task 0 | 16.2244 | 13.9749 | 17.7508 | 18.4345 | 15.9688 | 16.2961 |
| Task 1 | 16.5598 | 13.7922 | 17.8808 | 18.2632 | 16.0969 | 16.2037 |
| Task 2 | 16.5987 | 14.0454 | 17.5353 | 18.2866 | 15.9947 | 16.1997 |
| Task 3 | 16.6562 | 14.0228 | 17.8508 | 17.9348 | 16.0663 | 16.1588 |
| Task 4 | 16.6412 | 14.0746 | 17.7630 | 18.2087 | 15.6993 | 16.2314 |
| Task 5 | 16.7062 | 14.0404 | 17.7864 | 18.0732 | 16.0258 | 15.9943 |

### `si`

| After Task | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task 0 | 16.2277 | 13.9775 | 17.7562 | 18.4372 | 15.9714 | 16.2972 |
| Task 1 | 16.5034 | 13.7611 | 17.8289 | 18.2106 | 16.0608 | 16.1661 |
| Task 2 | 16.5036 | 13.9522 | 17.4674 | 18.1928 | 15.9371 | 16.1306 |
| Task 3 | 16.5551 | 13.9261 | 17.6819 | 17.8592 | 15.9408 | 16.0672 |
| Task 4 | 16.5096 | 13.9599 | 17.6077 | 18.0553 | 15.6323 | 16.1074 |
| Task 5 | 16.5045 | 13.9276 | 17.5829 | 17.9348 | 15.8099 | 15.8639 |

## 4. Saved Artifacts Verification

- `results_suite2_baselines/per_method/der_best.pt`: 7,479,901 bytes
- `results_suite2_baselines/per_method/o_lora_best.pt`: 3,227,357 bytes
- `results_suite2_baselines/per_method/si_best.pt`: 5,628,029 bytes
- `results_suite2_baselines/final_results.json`: 7,035 bytes
- `results_suite2_baselines/metrics.jsonl`: 10,179 bytes
- `results_suite2_baselines/train.log`: 14,812 bytes
