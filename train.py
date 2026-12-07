"""Main training & continual evaluation entrypoint for dendritic-swr, ablations, and CL baselines."""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from eval import evaluate_all_tasks, evaluate_on_task
from src.data.stream_dataset import (
    build_fineweb_edu_stream,
    build_high_shift_stream,
    build_synthetic_stream,
)
from src.models.baselines import (
    DERReplayBuffer,
    EWCBaseline,
    OLoRABaseline,
    RandomReplayBuffer,
    SIBaseline,
    StandardLoRABaseline,
)
from src.models.consolidation import SWRConsolidator
from src.models.dendritic_layer import DendriticSWRModel
from src.models.swr_buffer import HippocampalSWRBuffer
from src.utils.metrics import (
    compute_cl_metrics,
    format_comparison_table,
    get_amp_dtype,
    get_peak_vram_gb,
)
from src.utils.persistence import (
    DEFAULT_DRIVE_DIR,
    append_jsonl,
    atomic_json_save,
    atomic_torch_save,
    mount_google_drive,
    setup_drive_logger,
    verify_required_artifacts,
)

ALL_METHODS = (
    "dendritic_swr",
    "dendritic_no_sleep",
    "dendritic_random_replay",
    "dendritic_no_frozen_teacher",
    "dendritic_no_ce_anchor",
    "dendritic_no_l2_anchor",
    "lora_surprisal_replay",
    "lora_kl_replay",
    "lora_replay",
    "lora_param_matched",
    "o_lora",
    "der",
    "si",
    "lora",
    "ewc",
)

DENDRITIC_METHODS = {
    "dendritic_swr",
    "dendritic_no_sleep",
    "dendritic_random_replay",
    "dendritic_no_frozen_teacher",
    "dendritic_no_ce_anchor",
    "dendritic_no_l2_anchor",
}


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_causal_lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    shift_mask = attention_mask[:, 1:].float()
    token_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
    ).view(shift_labels.shape)
    return (token_loss * shift_mask).sum() / shift_mask.sum().clamp(min=1.0)


def _effective_lora_rank(method: str, default_rank: int) -> int:
    if method == "lora_param_matched":
        return 260
    return default_rank


def _build_model(
    method: str,
    model_name: str,
    dummy_mode: bool,
    device: torch.device,
    lora_rank: int = 4,
) -> torch.nn.Module:
    dtype = get_amp_dtype(device)
    rank = _effective_lora_rank(method, lora_rank)
    if method in DENDRITIC_METHODS:
        model: torch.nn.Module = DendriticSWRModel(
            model_name=model_name,
            dummy_mode=dummy_mode,
            torch_dtype=dtype,
        )
    elif method == "o_lora":
        model = OLoRABaseline(
            model_name=model_name,
            dummy_mode=dummy_mode,
            torch_dtype=dtype,
            rank=rank,
        )
    elif method == "si":
        model = SIBaseline(
            model_name=model_name,
            dummy_mode=dummy_mode,
            torch_dtype=dtype,
            rank=rank,
        )
    elif method in ("lora", "lora_replay", "lora_surprisal_replay", "lora_kl_replay", "lora_param_matched", "der"):
        model = StandardLoRABaseline(
            model_name=model_name,
            dummy_mode=dummy_mode,
            torch_dtype=dtype,
            rank=rank,
        )
    elif method == "ewc":
        model = EWCBaseline(
            model_name=model_name,
            dummy_mode=dummy_mode,
            torch_dtype=dtype,
            rank=rank,
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    return model.to(device)


def _count_params(params: list[torch.nn.Parameter]) -> int:
    return sum(int(p.numel()) for p in params)


def _make_checkpoint_payload(
    *,
    method: str,
    model_name: str,
    lora_rank: int,
    completed_methods: list[str],
    results_by_method: dict[str, Any],
    task_id: int,
    step_in_task: int,
    global_step: int,
    best_avg_ppl: float,
    zero_shot_losses: list[float],
    loss_matrix: list[list[float]],
    wake_pre_sleep_ppls: list[float],
    model: torch.nn.Module,
    wake_optimizer: torch.optim.Optimizer,
    sleep_optimizer: torch.optim.Optimizer | None = None,
    swr_buffer: Any = None,
) -> dict[str, Any]:
    return {
        "current_method": method,
        "model_name": model_name,
        "lora_rank": lora_rank,
        "completed_methods": list(completed_methods),
        "results_by_method": results_by_method,
        "task_id": task_id,
        "step_in_task": step_in_task,
        "global_step": global_step,
        "best_avg_ppl": best_avg_ppl,
        "best_global_ppl": best_avg_ppl,
        "zero_shot_losses": list(zero_shot_losses),
        "loss_matrix": [list(row) for row in loss_matrix],
        "wake_pre_sleep_ppls": list(wake_pre_sleep_ppls),
        "adapter_state": model.get_adapter_state_dict(),
        "wake_optimizer_state": wake_optimizer.state_dict(),
        "sleep_optimizer_state": sleep_optimizer.state_dict() if sleep_optimizer is not None else None,
        "swr_buffer_state": swr_buffer.state_dict() if swr_buffer is not None else None,
        "rng_state_py": random.getstate(),
        "rng_state_np": np.random.get_state(),
        "rng_state_torch": torch.get_rng_state(),
    }


def _run_lora_kl_replay(
    model: StandardLoRABaseline,
    swr_buffer: HippocampalSWRBuffer,
    sleep_optimizer: torch.optim.Optimizer,
    sleep_steps: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler,
) -> dict[str, Any]:
    """LoRA + stationary-teacher KL distillation replay ablation (no dendritic gating)."""
    frozen_lora = [
        (layer.lora_A.weight.detach().clone(), layer.lora_B.weight.detach().clone())
        for layer in model.adapter_layers
    ]
    model.train()
    kl_vals: list[float] = []
    temp = 2.0
    for _ in range(sleep_steps):
        batch = swr_buffer.sample(batch_size=batch_size, device=device)
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        weights = batch["weights"]
        autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_bf16 else nullcontext()

        # Swap in frozen pre-replay LoRA weights for Teacher pass
        curr_lora = [
            (layer.lora_A.weight.data.clone(), layer.lora_B.weight.data.clone())
            for layer in model.adapter_layers
        ]
        with torch.no_grad(), autocast_ctx:
            for layer, (wa, wb) in zip(model.adapter_layers, frozen_lora):
                layer.lora_A.weight.data.copy_(wa)
                layer.lora_B.weight.data.copy_(wb)
            t_out = model(input_ids=input_ids, attention_mask=attention_mask)
            t_logits = t_out.logits[:, :-1, :]
        for layer, (wa, wb) in zip(model.adapter_layers, curr_lora):
            layer.lora_A.weight.data.copy_(wa)
            layer.lora_B.weight.data.copy_(wb)

        with autocast_ctx:
            s_out = model(input_ids=input_ids, attention_mask=attention_mask)
            s_logits = s_out.logits[:, :-1, :]

        shift_mask = attention_mask[:, 1:].float()
        log_p_s = F.log_softmax(s_logits.float() / temp, dim=-1)
        p_t = F.softmax(t_logits.float() / temp, dim=-1)
        token_kl = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp**2)
        seq_kl = (token_kl * shift_mask).sum(dim=-1) / shift_mask.sum(dim=-1).clamp(min=1.0)
        kl_loss = (seq_kl * weights).mean()

        shift_labels = input_ids[:, 1:]
        token_ce = F.cross_entropy(
            s_logits.float().reshape(-1, s_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(shift_labels.shape)
        seq_ce = (token_ce * shift_mask).sum(dim=-1) / shift_mask.sum(dim=-1).clamp(min=1.0)
        ce_loss = (seq_ce * weights).mean()

        anchor = torch.tensor(0.0, device=device, dtype=torch.float32)
        for layer, (wa, wb) in zip(model.adapter_layers, frozen_lora):
            anchor = anchor + (layer.lora_A.weight.float() - wa.float()).pow(2).sum()
            anchor = anchor + (layer.lora_B.weight.float() - wb.float()).pow(2).sum()
        loss = kl_loss + 0.5 * ce_loss + 0.25 * anchor

        sleep_optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(sleep_optimizer)
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 0.5)
        scaler.step(sleep_optimizer)
        scaler.update()
        kl_vals.append(float(kl_loss.detach().item()))

    sleep_optimizer.zero_grad(set_to_none=True)
    cleared = swr_buffer.prune_to_reservoir(keep_ratio=0.25)
    return {
        "sleep_kl_start": round(kl_vals[0], 6) if kl_vals else 0.0,
        "sleep_kl_end": round(kl_vals[-1], 6) if kl_vals else 0.0,
        "sleep_steps_run": len(kl_vals),
        "cleared_items": cleared,
        "retained_reservoir": len(swr_buffer),
    }


def run_method(
    method: str,
    args: argparse.Namespace,
    tasks: list[dict[str, Any]],
    checkpoint_dir: Path,
    device: torch.device,
    logger: Any,
    resume_state: dict[str, Any] | None,
    completed_methods: list[str],
    results_by_method: dict[str, Any],
    best_global_ppl: float,
) -> tuple[dict[str, Any], float]:
    """Train and evaluate a single continual learning method across the task stream."""
    t_method_start = time.perf_counter()
    eff_rank = _effective_lora_rank(method, args.lora_rank)
    logger.info(
        f"=== Starting method '{method}' | model={args.model_name} | rank={eff_rank} | dummy={args.dummy_mode} ==="
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    use_bf16 = device.type == "cuda"
    amp_dtype = get_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    model = _build_model(
        method=method,
        model_name=args.model_name,
        dummy_mode=args.dummy_mode,
        device=device,
        lora_rank=args.lora_rank,
    )

    eval_loaders = [DataLoader(t["eval"], batch_size=args.batch_size, shuffle=False) for t in tasks]

    swr_buffer: Any = None
    consolidator: SWRConsolidator | None = None
    sleep_optimizer: torch.optim.Optimizer | None = None

    if method in DENDRITIC_METHODS:
        assert isinstance(model, DendriticSWRModel)
        trainable_params_wake = _count_params(model.wake_parameters())
        trainable_params_eval = _count_params(model.sleep_parameters())
        wake_optimizer = torch.optim.AdamW(model.wake_parameters(), lr=args.wake_lr, weight_decay=0.01)
        if method != "dendritic_no_sleep":
            sleep_optimizer = torch.optim.AdamW(model.sleep_parameters(), lr=args.sleep_lr, weight_decay=0.01)

        if method == "dendritic_random_replay":
            swr_buffer = RandomReplayBuffer(capacity=args.buffer_capacity, seed=args.seed)
        elif method != "dendritic_no_sleep":
            swr_buffer = HippocampalSWRBuffer(
                capacity=args.buffer_capacity,
                priority_alpha=0.7,
                surprisal_z_thresh=0.25,
                seed=args.seed,
            )

        if method != "dendritic_no_sleep":
            consolidator = SWRConsolidator(
                temperature=2.0,
                ce_weight=0.0 if method == "dendritic_no_ce_anchor" else 0.5,
                anchor_lambda=0.0 if method == "dendritic_no_l2_anchor" else 0.5,
                kl_converge_tol=0.01,
                noise_scale=0.015,
                max_grad_norm=0.5,
                reservoir_keep_ratio=0.25,
                freeze_teacher=(method != "dendritic_no_frozen_teacher"),
            )
    else:
        assert isinstance(model, StandardLoRABaseline)
        trainable_params_wake = _count_params(model.trainable_parameters())
        trainable_params_eval = trainable_params_wake
        wake_optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.wake_lr, weight_decay=0.01)
        if method == "lora_replay":
            swr_buffer = RandomReplayBuffer(capacity=args.buffer_capacity, seed=args.seed)
            sleep_optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.sleep_lr, weight_decay=0.01)
        elif method in ("lora_surprisal_replay", "lora_kl_replay"):
            swr_buffer = HippocampalSWRBuffer(
                capacity=args.buffer_capacity,
                priority_alpha=0.7,
                surprisal_z_thresh=0.25,
                seed=args.seed,
            )
            sleep_optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.sleep_lr, weight_decay=0.01)
        elif method == "der":
            swr_buffer = DERReplayBuffer(capacity=args.buffer_capacity, topk_logits=16, seed=args.seed)
            sleep_optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.sleep_lr, weight_decay=0.01)

    start_task_id = 0
    start_step_in_task = 0
    global_step = 0
    best_method_ppl = float("inf")
    zero_shot_losses: list[float] = []
    loss_matrix: list[list[float]] = []
    wake_pre_sleep_ppls: list[float] = []

    if resume_state is not None and resume_state.get("current_method") == method:
        logger.info(
            f"Restoring '{method}' from latest.pt at task={resume_state['task_id']}, "
            f"step_in_task={resume_state['step_in_task']}, global_step={resume_state['global_step']}"
        )
        model.load_adapter_state_dict(resume_state["adapter_state"])
        wake_optimizer.load_state_dict(resume_state["wake_optimizer_state"])
        if sleep_optimizer is not None and resume_state.get("sleep_optimizer_state") is not None:
            sleep_optimizer.load_state_dict(resume_state["sleep_optimizer_state"])
        if swr_buffer is not None and resume_state.get("swr_buffer_state") is not None:
            swr_buffer.load_state_dict(resume_state["swr_buffer_state"])
        start_task_id = int(resume_state["task_id"])
        start_step_in_task = int(resume_state["step_in_task"])
        global_step = int(resume_state["global_step"])
        best_method_ppl = float(resume_state["best_avg_ppl"])
        zero_shot_losses = list(resume_state["zero_shot_losses"])
        loss_matrix = [list(r) for r in resume_state["loss_matrix"]]
        wake_pre_sleep_ppls = list(resume_state.get("wake_pre_sleep_ppls", []))
        if "rng_state_py" in resume_state:
            random.setstate(resume_state["rng_state_py"])
        if "rng_state_np" in resume_state:
            np.random.set_state(resume_state["rng_state_np"])
        if "rng_state_torch" in resume_state:
            torch.set_rng_state(resume_state["rng_state_torch"])
    else:
        zero_shot_losses = evaluate_all_tasks(
            model=model,
            eval_loaders=eval_loaders,
            device=device,
            use_bf16=use_bf16,
            use_dendrites=False,
        )
        logger.info(f"[{method}] Zero-shot baseline losses: {[round(x, 4) for x in zero_shot_losses]}")

    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    metrics_path = checkpoint_dir / "metrics.jsonl"

    active_state = {
        "task_id": start_task_id,
        "step_in_task": start_step_in_task,
        "global_step": global_step,
    }

    try:
        for task_id in range(start_task_id, len(tasks)):
            task = tasks[task_id]
            train_loader = DataLoader(task["train"], batch_size=args.batch_size, shuffle=True)
            resume_skip = start_step_in_task if task_id == start_task_id else 0

            if method in DENDRITIC_METHODS:
                assert isinstance(model, DendriticSWRModel)
                model.set_phase("wake")
                model.assert_gradient_isolation("wake")
            elif method == "si":
                assert isinstance(model, SIBaseline)
                model.begin_task()

            model.train()
            wake_optimizer.zero_grad(set_to_none=True)

            max_steps = args.max_steps_per_task if args.max_steps_per_task > 0 else len(train_loader)
            step_in_task = 0
            accum_loss = 0.0
            accum_count = 0

            data_iter = iter(train_loader)
            while step_in_task < max_steps:
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    batch = next(data_iter)

                if step_in_task < resume_skip:
                    step_in_task += 1
                    continue

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_bf16 else nullcontext()

                with autocast_ctx:
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                    ce_loss = _compute_causal_lm_loss(out.logits, input_ids, attention_mask)
                    loss = ce_loss
                    if method == "ewc":
                        assert isinstance(model, EWCBaseline)
                        loss = loss + model.ewc_penalty(ewc_lambda=args.ewc_lambda)
                    elif method == "o_lora":
                        assert isinstance(model, OLoRABaseline)
                        loss = loss + model.orthogonal_penalty(orth_lambda=0.5)
                    elif method == "si":
                        assert isinstance(model, SIBaseline)
                        loss = loss + model.si_penalty(si_lambda=1.0)

                scaler.scale(loss / float(args.grad_accum)).backward()
                accum_loss += float(ce_loss.detach().item())
                accum_count += 1

                if isinstance(swr_buffer, HippocampalSWRBuffer):
                    surprisals = swr_buffer.compute_episode_surprisal(out.logits, input_ids, attention_mask)
                    swr_buffer.add_batch(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        surprisals=surprisals,
                        task_id=task_id,
                        step=global_step,
                    )
                elif isinstance(swr_buffer, RandomReplayBuffer):
                    swr_buffer.add_batch(input_ids=input_ids, attention_mask=attention_mask, task_id=task_id)
                elif isinstance(swr_buffer, DERReplayBuffer):
                    swr_buffer.add_batch(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        logits=out.logits,
                        task_id=task_id,
                    )

                step_in_task += 1
                global_step += 1
                active_state["task_id"] = task_id
                active_state["step_in_task"] = step_in_task
                active_state["global_step"] = global_step

                if (step_in_task % args.grad_accum == 0) or (step_in_task >= max_steps):
                    params_to_clip = (
                        model.wake_parameters()
                        if method in DENDRITIC_METHODS
                        else model.trainable_parameters()
                    )
                    scaler.unscale_(wake_optimizer)
                    torch.nn.utils.clip_grad_norm_(params_to_clip, 1.0)

                    if method == "si":
                        assert isinstance(model, SIBaseline)
                        prev_step_params = model.snapshot_step_params()
                        grads_snap = {
                            name: (p.grad.detach().float().cpu().clone() if p.grad is not None else torch.zeros_like(p.detach(), dtype=torch.float32, device="cpu"))
                            for name, p in model._named_trainable_params()
                        }
                        scaler.step(wake_optimizer)
                        scaler.update()
                        model.accumulate_step(prev_step_params, grads_snap)
                    else:
                        scaler.step(wake_optimizer)
                        scaler.update()

                    wake_optimizer.zero_grad(set_to_none=True)

                if global_step % args.save_steps == 0:
                    avg_step_loss = accum_loss / max(1, accum_count)
                    accum_loss = 0.0
                    accum_count = 0

                    payload = _make_checkpoint_payload(
                        method=method,
                        model_name=args.model_name,
                        lora_rank=eff_rank,
                        completed_methods=completed_methods,
                        results_by_method=results_by_method,
                        task_id=task_id,
                        step_in_task=step_in_task,
                        global_step=global_step,
                        best_avg_ppl=best_method_ppl,
                        zero_shot_losses=zero_shot_losses,
                        loss_matrix=loss_matrix,
                        wake_pre_sleep_ppls=wake_pre_sleep_ppls,
                        model=model,
                        wake_optimizer=wake_optimizer,
                        sleep_optimizer=sleep_optimizer,
                        swr_buffer=swr_buffer,
                    )
                    atomic_torch_save(payload, latest_path)
                    append_jsonl(
                        {
                            "event": "train_step",
                            "method": method,
                            "task_id": task_id,
                            "domain": task["domain"],
                            "step_in_task": step_in_task,
                            "global_step": global_step,
                            "loss": round(avg_step_loss, 6),
                            "swr_buffer_len": len(swr_buffer) if swr_buffer is not None else 0,
                        },
                        metrics_path,
                    )
                    logger.info(
                        f"[{method}] Task {task_id} ({task['domain']}) step {step_in_task}/{max_steps} "
                        f"| global_step={global_step} | loss={avg_step_loss:.4f} "
                        f"| buf={len(swr_buffer) if swr_buffer is not None else 0}"
                    )

                if args.stop_after_steps > 0 and global_step >= args.stop_after_steps:
                    payload = _make_checkpoint_payload(
                        method=method,
                        model_name=args.model_name,
                        lora_rank=eff_rank,
                        completed_methods=completed_methods,
                        results_by_method=results_by_method,
                        task_id=task_id,
                        step_in_task=step_in_task,
                        global_step=global_step,
                        best_avg_ppl=best_method_ppl,
                        zero_shot_losses=zero_shot_losses,
                        loss_matrix=loss_matrix,
                        wake_pre_sleep_ppls=wake_pre_sleep_ppls,
                        model=model,
                        wake_optimizer=wake_optimizer,
                        sleep_optimizer=sleep_optimizer,
                        swr_buffer=swr_buffer,
                    )
                    atomic_torch_save(payload, latest_path)
                    logger.info(f"[{method}] Early stop requested at global_step={global_step}. Saved latest.pt.")
                    raise SystemExit(0)

            # Pre-sleep wake dendrite evaluation (#1)
            if method in DENDRITIC_METHODS:
                wake_eval = evaluate_on_task(
                    model=model,
                    dataloader=eval_loaders[task_id],
                    device=device,
                    use_bf16=use_bf16,
                    use_dendrites=True,
                )
                wake_pre_sleep_ppls.append(round(wake_eval["ppl"], 4))
                logger.info(
                    f"[{method}] Pre-sleep wake eval (dendrites=ON) Task {task_id}: ppl={wake_eval['ppl']:.4f}"
                )

            # End-of-task consolidation or regularization update
            if method in DENDRITIC_METHODS and method != "dendritic_no_sleep":
                assert isinstance(model, DendriticSWRModel)
                assert swr_buffer is not None and consolidator is not None and sleep_optimizer is not None
                sleep_stats = consolidator.consolidate(
                    model=model,
                    swr_buffer=swr_buffer,
                    sleep_optimizer=sleep_optimizer,
                    sleep_steps=args.sleep_steps,
                    batch_size=args.batch_size,
                    device=device,
                    use_bf16=use_bf16,
                )
                wake_optimizer = torch.optim.AdamW(model.wake_parameters(), lr=args.wake_lr, weight_decay=0.01)
                append_jsonl(
                    {
                        "event": "sleep_consolidation",
                        "method": method,
                        "task_id": task_id,
                        "domain": task["domain"],
                        "global_step": global_step,
                        **sleep_stats,
                    },
                    metrics_path,
                )
                logger.info(
                    f"[{method}] Sleep consolidation after Task {task_id}: "
                    f"KL {sleep_stats['sleep_kl_start']:.4f} -> {sleep_stats['sleep_kl_end']:.4f}, "
                    f"branches_reset={sleep_stats['branches_reset']}, cleared={sleep_stats['cleared_items']}"
                )
            elif method == "ewc":
                assert isinstance(model, EWCBaseline)
                model.update_fisher(train_loader, device=device, max_batches=32, use_bf16=use_bf16)
                logger.info(f"[{method}] Updated diagonal Fisher matrix after Task {task_id}")
            elif method == "o_lora":
                assert isinstance(model, OLoRABaseline)
                model.commit_task_subspace()
                logger.info(f"[{method}] Committed orthogonal LoRA subspace after Task {task_id}")
            elif method == "si":
                assert isinstance(model, SIBaseline)
                model.end_task(damping=1e-3)
                logger.info(f"[{method}] Updated SI importance Omega after Task {task_id}")
            elif method in ("lora_replay", "lora_surprisal_replay"):
                assert isinstance(model, StandardLoRABaseline)
                assert swr_buffer is not None and sleep_optimizer is not None
                if len(swr_buffer) > 0:
                    model.train()
                    replay_losses: list[float] = []
                    for _ in range(args.sleep_steps):
                        rep_batch = swr_buffer.sample(batch_size=args.batch_size, device=device)
                        rep_ids = rep_batch["input_ids"]
                        rep_mask = rep_batch["attention_mask"]
                        autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_bf16 else nullcontext()
                        with autocast_ctx:
                            rep_out = model(input_ids=rep_ids, attention_mask=rep_mask)
                            rep_loss = _compute_causal_lm_loss(rep_out.logits, rep_ids, rep_mask)
                        sleep_optimizer.zero_grad(set_to_none=True)
                        scaler.scale(rep_loss).backward()
                        scaler.unscale_(sleep_optimizer)
                        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 0.5)
                        scaler.step(sleep_optimizer)
                        scaler.update()
                        replay_losses.append(float(rep_loss.detach().item()))
                    sleep_optimizer.zero_grad(set_to_none=True)
                    cleared = swr_buffer.prune_to_reservoir(keep_ratio=0.25)
                    logger.info(
                        f"[{method}] Replay after Task {task_id}: "
                        f"loss {replay_losses[0]:.4f} -> {replay_losses[-1]:.4f}, cleared={cleared}, retained={len(swr_buffer)}"
                    )
            elif method == "lora_kl_replay":
                assert isinstance(model, StandardLoRABaseline)
                assert isinstance(swr_buffer, HippocampalSWRBuffer) and sleep_optimizer is not None
                if len(swr_buffer) > 0:
                    kl_stats = _run_lora_kl_replay(
                        model=model,
                        swr_buffer=swr_buffer,
                        sleep_optimizer=sleep_optimizer,
                        sleep_steps=args.sleep_steps,
                        batch_size=args.batch_size,
                        device=device,
                        use_bf16=use_bf16,
                        amp_dtype=amp_dtype,
                        scaler=scaler,
                    )
                    logger.info(f"[{method}] LoRA KL replay after Task {task_id}: {kl_stats}")
            elif method == "der":
                assert isinstance(model, StandardLoRABaseline)
                assert isinstance(swr_buffer, DERReplayBuffer) and sleep_optimizer is not None
                if len(swr_buffer) > 0:
                    model.train()
                    der_losses: list[float] = []
                    for _ in range(args.sleep_steps):
                        rep_batch = swr_buffer.sample(batch_size=args.batch_size, device=device)
                        rep_ids = rep_batch["input_ids"]
                        rep_mask = rep_batch["attention_mask"]
                        topk_vals = rep_batch["topk_vals"]
                        topk_idx = rep_batch["topk_idx"]
                        autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_bf16 else nullcontext()
                        with autocast_ctx:
                            rep_out = model(input_ids=rep_ids, attention_mask=rep_mask)
                            s_logits = rep_out.logits[:, :-1, :].float()
                        ce_l = _compute_causal_lm_loss(rep_out.logits, rep_ids, rep_mask)
                        pred_topk = torch.gather(s_logits, dim=-1, index=topk_idx)
                        shift_mask = rep_mask[:, 1:].unsqueeze(-1).float()
                        mse_l = ((pred_topk - topk_vals).pow(2) * shift_mask).sum() / (
                            shift_mask.sum().clamp(min=1.0) * topk_vals.size(-1)
                        )
                        der_loss = 0.5 * ce_l + 0.5 * mse_l
                        sleep_optimizer.zero_grad(set_to_none=True)
                        scaler.scale(der_loss).backward()
                        scaler.unscale_(sleep_optimizer)
                        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 0.5)
                        scaler.step(sleep_optimizer)
                        scaler.update()
                        der_losses.append(float(der_loss.detach().item()))
                    sleep_optimizer.zero_grad(set_to_none=True)
                    cleared = swr_buffer.prune_to_reservoir(keep_ratio=0.25)
                    logger.info(
                        f"[{method}] DER++ replay after Task {task_id}: "
                        f"loss {der_losses[0]:.4f} -> {der_losses[-1]:.4f}, cleared={cleared}, retained={len(swr_buffer)}"
                    )

            # Post-task evaluation
            eval_with_dendrites = method == "dendritic_no_sleep"
            if method in DENDRITIC_METHODS:
                assert isinstance(model, DendriticSWRModel)
                model.set_phase("eval")
                model.assert_gradient_isolation("eval")

            task_losses = evaluate_all_tasks(
                model=model,
                eval_loaders=eval_loaders,
                device=device,
                use_bf16=use_bf16,
                use_dendrites=eval_with_dendrites,
            )
            loss_matrix.append(task_losses)

            seen_ppls = [math.exp(min(task_losses[j], 20.0)) for j in range(task_id + 1)]
            avg_seen_ppl = sum(seen_ppls) / len(seen_ppls)
            append_jsonl(
                {
                    "event": "task_eval",
                    "method": method,
                    "task_id": task_id,
                    "domain": task["domain"],
                    "global_step": global_step,
                    "avg_seen_ppl": round(avg_seen_ppl, 4),
                    "eval_losses": [round(x, 6) for x in task_losses],
                },
                metrics_path,
            )
            logger.info(
                f"[{method}] Post-Task {task_id} eval (dendrites={eval_with_dendrites}) "
                f"| avg_seen_ppl={avg_seen_ppl:.4f} | losses={[round(x, 4) for x in task_losses]}"
            )

            if avg_seen_ppl < best_method_ppl:
                best_method_ppl = avg_seen_ppl
                method_best_path = checkpoint_dir / f"{method}_best.pt"
                best_payload = _make_checkpoint_payload(
                    method=method,
                    model_name=args.model_name,
                    lora_rank=eff_rank,
                    completed_methods=completed_methods,
                    results_by_method=results_by_method,
                    task_id=task_id,
                    step_in_task=step_in_task,
                    global_step=global_step,
                    best_avg_ppl=best_method_ppl,
                    zero_shot_losses=zero_shot_losses,
                    loss_matrix=loss_matrix,
                    wake_pre_sleep_ppls=wake_pre_sleep_ppls,
                    model=model,
                    wake_optimizer=wake_optimizer,
                    sleep_optimizer=sleep_optimizer,
                    swr_buffer=swr_buffer,
                )
                atomic_torch_save(best_payload, method_best_path)
                if method == "dendritic_swr" or not best_path.exists() or avg_seen_ppl < best_global_ppl:
                    best_global_ppl = min(best_global_ppl, avg_seen_ppl)
                    atomic_torch_save(best_payload, best_path)
                    logger.info(f"[{method}] Saved new best.pt & {method_best_path.name} (avg_seen_ppl={avg_seen_ppl:.4f})")

            end_task_payload = _make_checkpoint_payload(
                method=method,
                model_name=args.model_name,
                lora_rank=eff_rank,
                completed_methods=completed_methods,
                results_by_method=results_by_method,
                task_id=task_id + 1,
                step_in_task=0,
                global_step=global_step,
                best_avg_ppl=best_method_ppl,
                zero_shot_losses=zero_shot_losses,
                loss_matrix=loss_matrix,
                wake_pre_sleep_ppls=wake_pre_sleep_ppls,
                model=model,
                wake_optimizer=wake_optimizer,
                sleep_optimizer=sleep_optimizer,
                swr_buffer=swr_buffer,
            )
            atomic_torch_save(end_task_payload, latest_path)

    except Exception:
        try:
            emergency_payload = _make_checkpoint_payload(
                method=method,
                model_name=args.model_name,
                lora_rank=eff_rank,
                completed_methods=completed_methods,
                results_by_method=results_by_method,
                task_id=active_state["task_id"],
                step_in_task=active_state["step_in_task"],
                global_step=active_state["global_step"],
                best_avg_ppl=best_method_ppl,
                zero_shot_losses=zero_shot_losses,
                loss_matrix=loss_matrix,
                wake_pre_sleep_ppls=wake_pre_sleep_ppls,
                model=model,
                wake_optimizer=wake_optimizer,
                sleep_optimizer=sleep_optimizer,
                swr_buffer=swr_buffer,
            )
            atomic_torch_save(emergency_payload, latest_path)
        except Exception:
            pass
        raise

    summary = compute_cl_metrics(loss_matrix=loss_matrix, zero_shot_losses=zero_shot_losses)
    summary["peak_vram_gb"] = get_peak_vram_gb()
    summary["wall_clock_sec"] = round(time.perf_counter() - t_method_start, 2)
    summary["trainable_params_wake"] = trainable_params_wake
    summary["trainable_params_eval"] = trainable_params_eval
    summary["lora_rank"] = eff_rank
    summary["model_name"] = args.model_name
    summary["num_tasks"] = len(tasks)
    if wake_pre_sleep_ppls:
        summary["wake_pre_sleep_ppls"] = wake_pre_sleep_ppls
    if method in DENDRITIC_METHODS and method != "dendritic_no_sleep":
        on_losses = evaluate_all_tasks(
            model=model,
            eval_loaders=eval_loaders,
            device=device,
            use_bf16=use_bf16,
            use_dendrites=True,
        )
        summary["dendrite_on_final_ppl"] = round(
            sum(math.exp(min(l, 20.0)) for l in on_losses) / len(on_losses), 4
        )
    return summary, best_global_ppl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Dendritic-SWR and CL baselines.")
    parser.add_argument(
        "--method",
        type=str,
        default="all",
        help="Single method, comma-separated list of methods, or 'all'.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="fineweb_edu",
        choices=["fineweb_edu", "high_shift"],
    )
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--checkpoint_dir", type=str, default=DEFAULT_DRIVE_DIR)
    parser.add_argument("--local_mode", action="store_true")
    parser.add_argument("--dummy_mode", action="store_true")
    parser.add_argument("--num_tasks", type=int, default=6)
    parser.add_argument("--samples_per_task", type=int, default=2000)
    parser.add_argument("--max_steps_per_task", type=int, default=0)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--sleep_steps", type=int, default=50)
    parser.add_argument("--buffer_capacity", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--wake_lr", type=float, default=5e-4)
    parser.add_argument("--sleep_lr", type=float, default=1e-4)
    parser.add_argument("--ewc_lambda", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop_after_steps", type=int, default=0)
    return parser.parse_args()


def _resolve_methods(method_arg: str) -> list[str]:
    if method_arg == "all":
        return ["dendritic_swr", "lora", "ewc"]
    parts = [m.strip() for m in method_arg.split(",") if m.strip()]
    for m in parts:
        if m not in ALL_METHODS:
            raise ValueError(f"Unknown method '{m}'. Valid choices: {ALL_METHODS}")
    return parts


def main() -> None:
    args = parse_args()
    checkpoint_dir = mount_google_drive(args.checkpoint_dir, local_mode=args.local_mode)
    logger = setup_drive_logger(checkpoint_dir / "train.log")

    exit_code = 0
    try:
        set_deterministic_seed(args.seed)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            selected_dtype = get_amp_dtype(torch.device("cuda"))
            logger.info(
                f"CUDA device: {torch.cuda.get_device_name(0)} | TF32 enabled | AMP dtype={selected_dtype}"
            )
        else:
            logger.info("Running on CPU (float32).")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if args.dummy_mode:
            tasks = build_synthetic_stream(
                num_tasks=args.num_tasks,
                samples_per_task=args.samples_per_task,
                seq_len=args.seq_len,
                seed=args.seed,
            )
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
            builder = build_high_shift_stream if args.benchmark == "high_shift" else build_fineweb_edu_stream
            tasks = builder(
                tokenizer=tokenizer,
                cache_dir=checkpoint_dir / "data_cache",
                num_tasks=args.num_tasks,
                samples_per_task=args.samples_per_task,
                seq_len=args.seq_len,
                seed=args.seed,
                logger=logger,
            )

        methods_to_run = _resolve_methods(args.method)

        latest_path = checkpoint_dir / "latest.pt"
        resume_state: dict[str, Any] | None = None
        completed_methods: list[str] = []
        results_by_method: dict[str, Any] = {}
        best_global_ppl = float("inf")

        if latest_path.exists() and latest_path.stat().st_size > 0:
            resume_state = torch.load(latest_path, map_location="cpu", weights_only=False)
            completed_methods = list(resume_state.get("completed_methods", []))
            results_by_method = dict(resume_state.get("results_by_method", {}))
            best_global_ppl = float(resume_state.get("best_global_ppl", float("inf")))
            logger.info(
                f"Auto-resuming from {latest_path} | completed_methods={completed_methods} "
                f"| current_method={resume_state.get('current_method')}"
            )

        for method in methods_to_run:
            if method in completed_methods:
                logger.info(f"Skipping already completed method '{method}'.")
                continue

            summary, best_global_ppl = run_method(
                method=method,
                args=args,
                tasks=tasks,
                checkpoint_dir=checkpoint_dir,
                device=device,
                logger=logger,
                resume_state=resume_state,
                completed_methods=completed_methods,
                results_by_method=results_by_method,
                best_global_ppl=best_global_ppl,
            )
            resume_state = None
            completed_methods.append(method)
            results_by_method[method] = summary
            atomic_torch_save(
                {
                    "current_method": None,
                    "model_name": args.model_name,
                    "completed_methods": list(completed_methods),
                    "results_by_method": results_by_method,
                    "best_global_ppl": best_global_ppl,
                },
                latest_path,
            )

        final_payload = {
            "model_name": args.model_name,
            "benchmark": args.benchmark,
            "num_tasks": args.num_tasks,
            "samples_per_task": args.samples_per_task,
            "seed": args.seed,
            "results": results_by_method,
            "comparison_table_md": format_comparison_table(results_by_method),
        }
        atomic_json_save(final_payload, checkpoint_dir / "final_results.json")
        logger.info("Final Comparison Table:\n" + final_payload["comparison_table_md"])

        if not verify_required_artifacts(checkpoint_dir, ("best.pt", "final_results.json")):
            raise RuntimeError("Artifact verification failed: best.pt or final_results.json is missing/empty.")
        logger.info(f"Verified required artifacts in {checkpoint_dir}")

    except SystemExit as exc:
        exit_code = int(exc.code) if isinstance(exc.code, int) else 0
    except Exception:
        exit_code = 1
        logger.error("Fatal error during training:\n" + traceback.format_exc())
    finally:
        for handler in list(logger.handlers):
            handler.flush()
        logger.info(f"Training entrypoint exiting with code={exit_code}")

    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
