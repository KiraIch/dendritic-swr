# `PAPER_NOTES.md` — Paper Drafting & Skeleton Handoff Guide

This document provides structured, strictly verified facts, claim boundaries, hyperparameter tables, proposed paper outline, and reviewer defense points for drafting a research paper skeleton on **`dendritic-swr`**.

---

## 1. Core Thesis & Verified Claim Boundaries

### Title Candidates
- *Two-Compartment Dendritic Gating with Stationary-Teacher Sharp-Wave Ripple Consolidation for Continual Language Model Adaptation*
- *Decoupling Fast Plasticity and Slow Consolidation: Two-Compartment Dendritic Continual Learning for LLMs*

### What IS Strictly Supported by Evidence
1. **Zero Forgetting + Positive BWT on Continual Domain Pretraining (`FineWeb-Edu`)**:
   - **3-Seed Statistical Significance (`Qwen/Qwen3.5-0.8B`, seeds `42, 123, 2026`)**:
     - `dendritic_swr`: `16.2494 ± 0.1583` PPL, `0.01% ± 0.01%` forgetting, `+0.0048 ± 0.0007` BWT (NLL), `+0.0796 ± 0.0010` FWT (NLL).
     - Paired two-sided Student's t-test on Avg Final PPL: significantly outperforms `lora` (`16.5636`, `t=-10.67, p=0.0087`), `ewc` (`16.5485`, `t=-41.45, p=0.0006`), and `lora_replay` (`16.5456`, `t=-15.10, p=0.0044`).
2. **8.1× Forgetting Reduction Under High Distribution Shift (`high_shift`, single seed `42`, `Qwen/Qwen3.5-0.8B`)**:
   - Across heterogeneous tasks (Python Code → GSM8K Math → PubMedQA Medical → Finance Alpaca → Japanese Wiki → German Wiki):
   - `dendritic_swr` reduces forgetting from `40.28%` (`lora`), `39.56%` (`ewc`), `36.42%` (`si`), `47.34%` (`o_lora`), `11.86%` (`lora_replay`), and `7.53%` (`der`) down to **`4.97%`**, achieving the best BWT (`-0.0456`) and FWT (`+0.0398`).
3. **Same-Family Cross-Scale Scaling (`Qwen/Qwen3.5-0.8B → 2B`, single seed `42`)** + Cross-Model (`Qwen/Qwen2.5-0.5B`):
   - On `Qwen/Qwen3.5-2B`, `dendritic_swr` achieves `12.9294` PPL (`0.00%` forgetting, `+0.0063` BWT, `+0.0468` FWT), outperforming `ewc` (`13.1028 / 1.75%`), `lora_replay` (`13.1369 / 1.65%`), and `lora` (`13.1458 / 1.98%`) with `8.144 GB` peak VRAM.
4. **Mechanism Attribution (Suite 1 Ablations, single seed `42`, `Qwen/Qwen3.5-0.8B`)**:
   - **Not a parameter-count artifact**: `lora_param_matched` (`rank=260`, `12.78M` eval params = $65\times$ Rank-4 LoRA) *worsens* forgetting to `2.60%` (`16.5628` PPL). `dendritic_swr` uses only `196,608` eval params ($1.0\times$ Rank-4 LoRA).
   - **Stationary Teacher snapshot is critical**: Removing it (`dendritic_no_frozen_teacher`) causes Teacher–Student co-drift collapse (`27.5235` PPL, `28.09%` forgetting).
   - **Sleep consolidation transfers wake plasticity**: Without sleep (`dendritic_no_sleep`), PPL degrades to `16.3622`; after sleep + branch reset, `use_dendrites=False` matches `use_dendrites=True` within `0.004–0.029` PPL (`0.8B`/`2B`).

### Scope & Honest Boundaries (Do NOT Overclaim)
- Multi-seed (`3 seeds`) was run on the primary `Qwen/Qwen3.5-0.8B` `FineWeb-Edu` comparison (`dendritic_swr`, `lora_replay`, `lora`, `ewc`).
- Suite 1 (ablations), Suite 2 (`o_lora`, `der`, `si`), Suite 4 (`high_shift`), and Suite 5 (`Qwen3.5-2B`) are single-seed (`seed=42`) runs.
- On `high_shift`, `der` (`11.9064`) and `dendritic_swr` (`11.9317`) have comparable Avg Final PPL (`Δ = 0.025`), while `dendritic_swr` leads clearly on Forgetting (`4.97%` vs `7.53%`), BWT (`-0.0456` vs `-0.0724`), and FWT (`+0.0398` vs `+0.0025`).

---

## 2. Suggested Paper Outline & Visuals Mapping

1. **Section 1: Introduction**
   - Stability–plasticity dilemma in continual LLM adaptation; why static LoRA forgets (`40.28%` on `high_shift`) and naive parameter scaling (`rank=260`) worsens interference (`2.60%` vs `1.72%`).
   - Biological inspiration: Two-compartment pyramidal neurons (basal vs apical coincidence gating) + Hippocampal Sharp-Wave Ripple (SWR) offline consolidation.
   - *Figure 1*: Architecture diagram showing Wake phase (frozen backbone + slow adapter, trainable $K=8$ Top-2 apical branches + causal EMA + coincidence gate) vs Sleep phase (stationary Teacher snapshot $\theta_{\text{slow}}^{(0)}$ distilling into Student $\theta_{\text{slow}}$ via KL + clean CE + L2 anchor, followed by branch reset & 25% reservoir pruning).
2. **Section 2: Related Work**
   - Parameter-efficient continual learning (`LoRA`, `O-LoRA`), regularization (`EWC`, `SI`), replay & dark-knowledge distillation (`DER++`, `SWR` replay), and complementary learning systems / dendritic gating.
3. **Section 3: Method (`dendritic-swr`)**
   - Exact equations from `REPORT.md` Section 2 (`TwoCompartmentFFN`, strictly causal EMA, bounded coincidence gate, Welford surprisal admission, stationary-Teacher sleep loss).
   - Emphasize strict Wake/Sleep gradient isolation and `1.0×` inference parameter footprint (`use_dendrites=False`).
4. **Section 4: Experimental Setup**
   - `FineWeb-Edu` 6-domain stream & `high_shift` 6-task heterogeneous benchmark; exact metric definitions (`Avg Final PPL`, `BWT`, `FWT`, `Forgetting Rate`); baselines (`LoRA`, `EWC`, `SI`, `O-LoRA`, `LoRA+Replay`, `DER++`, `LoRA Rank=260`).
5. **Section 5: Main Results**
   - *Table 1*: 3-seed `Qwen/Qwen3.5-0.8B` (`FineWeb-Edu`) with paired t-test p-values (`p < 0.01`).
   - *Table 2*: `high_shift` 7-method comparison + *Figure 2*: $6 \times 6$ forgetting heatmap comparing `dendritic_swr` vs `LoRA` and `O-LoRA`.
   - *Table 3*: Same-family scaling (`Qwen3.5-0.8B → 2B`) + `Qwen2.5-0.5B`.
6. **Section 6: Ablation Studies & Analysis**
   - *Table 4 / Figure 3*: Component ablations (Suite 1) + v1 vs v2 stationary Teacher post-mortem.
   - *Table 5*: Wake pre-sleep vs post-sleep (`use_dendrites=True` vs `False`) proving complete consolidation.
   - Computational cost discussion: `~2×` wall-clock (`1801 s` vs `786 s` on `0.8B`) and `8.14–11.16 GB` peak VRAM (well within 24GB L4), with `1.0×` inference cost.
7. **Section 7: Conclusion & Limitations**

---

## 3. Complete Hyperparameter & Implementation Table (For Appendix)

| Component | Parameter | Value | Source File |
| --- | --- | --- | --- |
| Backbone | Models | `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B` | `src/models/dendritic_layer.py` |
| Precision | Backbone / Master Weights | `bfloat16` AMP + TF32 / `float32` adapters | `train.py`, `src/utils/metrics.py` |
| Basal Slow Adapter | `slow_rank`, `slow_alpha` | `4`, `8.0` (scale `2.0`) | `src/models/dendritic_layer.py` |
| Apical Branches | `num_branches` ($K$), `top_k`, `branch_dim` | `8`, `2`, `32` | `src/models/dendritic_layer.py` |
| Causal Context | `context_window` ($W$), `context_decay` ($\gamma$) | `8`, `0.7` (`padding_side="right"`) | `src/models/dendritic_layer.py` |
| Branch Reset | `usage_threshold`, `norm_threshold` | `0.15`, `2.0` (min top-2 refreshed) | `src/models/dendritic_layer.py` |
| SWR Buffer | `capacity`, `priority_alpha`, `surprisal_z_thresh` | `512`, `0.7`, `0.25` | `src/models/swr_buffer.py` |
| Reservoir | `reservoir_keep_ratio` | `0.25` (task-balanced) | `src/models/swr_buffer.py` |
| Sleep Distillation | `sleep_steps`, `temperature`, `ce_weight`, `anchor_lambda` | `50`, `2.0`, `0.5`, `0.5` | `src/models/consolidation.py` |
| Sleep Perturbation | `noise_scale`, `mix_prob`, `max_grad_norm` | `0.015`, `0.0`, `0.5` | `src/models/consolidation.py` |
| Optimization | `wake_lr`, `sleep_lr`, `seq_len`, effective batch | `5e-4`, `1e-4`, `256`, `16` (`4×4` or `2×8`) | `train.py` |
| Baselines | `ewc_lambda`, `orth_lambda`, `si_lambda`, `der topk` | `100.0`, `0.5`, `1.0`, `16` | `src/models/baselines.py`, `train.py` |

---

## 4. Artifact Index

- Full Technical Report: `REPORT.md`
- Main Summary: `README.md`
- 0.5B v1 & v2 Logs: `EXPERIMENT_LOG_v1.md`, `EXPERIMENT_LOG.md`, `results_v1/`, `results/`
- 0.8B Main & `lora_replay`: `EXPERIMENT_LOG_qwen35_0.8b.md`, `EXPERIMENT_LOG_qwen35_0.8b_lora_replay.md`, `results_qwen35_0.8b/`, `results_qwen35_0.8b_lora_replay/`
- Suite 1 (Ablations + `rank=260`): `EXPERIMENT_LOG_suite1_ablations.md`, `results_suite1_ablations/`
- Suite 2 (`O-LoRA`, `DER++`, `SI`): `EXPERIMENT_LOG_suite2_baselines.md`, `results_suite2_baselines/`
- Suite 3 (Multi-Seed + t-test): `MULTISEED_SUMMARY_qwen35_0.8b.md`, `results_qwen35_0.8b_s123/`, `results_qwen35_0.8b_s2026/`
- Suite 4 (`high_shift`): `EXPERIMENT_LOG_suite4_high_shift.md`, `results_suite4_high_shift/`
- Suite 5 (`Qwen/Qwen3.5-2B`): `EXPERIMENT_LOG_qwen35_2b.md`, `results_qwen35_2b/`
