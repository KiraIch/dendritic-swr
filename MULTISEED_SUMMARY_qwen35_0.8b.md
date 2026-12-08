# Multi-Seed Statistical Summary

- **Seeds aggregated**: 3 (`[42, 123, 2026]`, from 4 result files: `results_qwen35_0.8b/final_results.json, results_qwen35_0.8b_lora_replay/final_results.json, results_qwen35_0.8b_s123/final_results.json, results_qwen35_0.8b_s2026/final_results.json`)

| Method | Avg Final PPL (mean ± std) | BWT NLL (mean ± std) | Forgetting % (mean ± std) | FWT NLL (mean ± std) | Paired t-test vs `dendritic_swr` (PPL p-value) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dendritic_swr` | 16.2494 ± 0.1583 | +0.0048 ± 0.0007 | 0.01% ± 0.01% | +0.0796 ± 0.0010 | - |
| `lora` | 16.5636 ± 0.2049 | -0.0194 ± 0.0031 | 1.96% ± 0.32% | +0.0683 ± 0.0016 | t=-10.67, p=0.0087 |
| `ewc` | 16.5485 ± 0.1624 | -0.0195 ± 0.0011 | 1.97% ± 0.11% | +0.0692 ± 0.0014 | t=-41.45, p=0.0006 |
| `lora_replay` | 16.5456 ± 0.1742 | -0.0177 ± 0.0018 | 1.79% ± 0.18% | +0.0690 ± 0.0017 | t=-15.10, p=0.0044 |
