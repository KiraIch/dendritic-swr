# Phase 1 Handoff — `dendritic-swr`

**Status**: Phase 1 implementation complete. Ready for **Phase 2 Audit (Gates 1–4)** by `Gemini 4 Neon`.
**Cloud GPU Execution**: None executed (per Phase 1 gate).

## Implemented Files
- `pyproject.toml`, `requirements.txt`: Project metadata and dependencies (`torch>=2.2`, `transformers>=4.44`, `datasets>=2.20`, `accelerate>=0.33`, `numpy`, `tqdm`).
- `src/utils/persistence.py`: `mount_google_drive` (strict MyDrive check, no ephemeral fallback unless `--local_mode`), `atomic_torch_save`, `atomic_json_save`, `append_jsonl`, `setup_drive_logger`, `verify_required_artifacts`.
- `src/utils/metrics.py`: `compute_cl_metrics` (BWT, FWT, Perplexity, Forgetting Rate), `get_peak_vram_gb`, `format_comparison_table`.
- `src/models/dendritic_layer.py`: `DummyCausalLM`, `TwoCompartmentFFN` ($K=8$ sparse Top-2 routed apical branches, causal EMA context in `float32`, bounded calcium coincidence gating, Rank-4 neocortical slow-weight adapter, saturated branch reset), `DendriticSWRModel` with `set_phase` and `assert_gradient_isolation`.
- `src/models/swr_buffer.py`: `HippocampalSWRBuffer` (dynamic surprisal admission, CPU tensor storage, prioritized replay sampling, counterfactual latent perturbation in `float32`, full `state_dict`/`load_state_dict`).
- `src/models/consolidation.py`: `SWRConsolidator` (KL distillation from apical-gated teacher to slow-weight student in `float32`, early-stop convergence check, saturated dendritic branch reset, SWR buffer prune to reservoir (`prune_to_reservoir`)).
- `src/models/baselines.py`: `StandardLoRABaseline` and `EWCBaseline` (diagonal Fisher in `float32`, serialized in `get_adapter_state_dict`).
- `src/data/stream_dataset.py`: 6-domain `HuggingFaceFW/fineweb-edu` (`sample-10BT`) stream builder with local caching + `build_synthetic_stream` for CPU smoke tests.
- `eval.py`, `train.py`: Wake-sleep closed loop + LoRA/EWC baselines, `bfloat16` AMP + TF32 on CUDA, `latest.pt` auto-resume, `best.pt` + `final_results.json` atomic saves, outer `try...except...finally` protection.
- `tests/smoke_test.py`: End-to-end dummy run + interrupt/auto-resume verification test (to be executed in Phase 3).
- `scripts/run_colab_l4.sh`: Colab L4 execution template with `--timeout 14400`, Drive logging, artifact checks, and `colab session stop` cleanup trap.

## Verification
- `python3 -m py_compile` passed with exit code `0` across all 14 Python files.
