"""Main training & continual evaluation entrypoint for dendritic-swr and baselines."""

from __future__ import annotations

import argparse
import math
import random
import sys
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from eval import evaluate_all_tasks
from src.data.stream_dataset import build_fineweb_edu_stream, build_synthetic_stream
from src.models.baselines import EWCBaseline, RandomReplayBuffer, StandardLoRABaseline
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


def _build_model(
    method: str,
    model_name: str,
    dummy_mode: bool,
    device: torch.device,
) -> torch.nn.Module:
    dtype = get_amp_dtype(device)
    if method == "dendritic_swr":
        model: torch.nn.Module = DendriticSWRModel(
            model_name=model_name,
            dummy_mode=dummy_mode,
            torch_dtype=dtype,
        )
    elif method in ("lora", "lora_replay"):
        model = StandardLoRABaseline(
            model_name=model_name,
            dummy_mode=dummy_mode,
            torch_dtype=dtype,
        )
    elif method == "ewc":
        model = EWCBaseline(
            model_name=model_name,
            dummy_mode=dummy_mode,
            torch_dtype=dtype,
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    return model.to(device)


def _make_checkpoint_payload(
    *,
    method: str,
    model_name: str,
    completed_methods: list[str],
    results_by_method: dict[str, Any],
    task_id: int,
    step_in_task: int,
    global_step: int,
    best_avg_ppl: float,
    zero_shot_losses: list[float],
    loss_matrix: list[list[float]],
    model: torch.nn.Module,
    wake_optimizer: torch.optim.Optimizer,
    sleep_optimizer: torch.optim.Optimizer | None = None,
    swr_buffer: HippocampalSWRBuffer | RandomReplayBuffer | None = None,
) -> dict[str, Any]:
    return {
        "current_method": method,
        "model_name": model_name,
        "completed_methods": list(completed_methods),
        "results_by_method": results_by_method,
        "task_id": task_id,
        "step_in_task": step_in_task,
        "global_step": global_step,
        "best_avg_ppl": best_avg_ppl,
        "best_global_ppl": best_avg_ppl,
        "zero_shot_losses": list(zero_shot_losses),
        "loss_matrix": [list(row) for row in loss_matrix],
        "adapter_state": model.get_adapter_state_dict(),
        "wake_optimizer_state": wake_optimizer.state_dict(),
        "sleep_optimizer_state": sleep_optimizer.state_dict() if sleep_optimizer is not None else None,
        "swr_buffer_state": swr_buffer.state_dict() if swr_buffer is not None else None,
        "rng_state_py": random.getstate(),
        "rng_state_np": np.random.get_state(),
        "rng_state_torch": torch.get_rng_state(),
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
    logger.info(f"=== Starting method '{method}' | model={args.model_name} | dummy={args.dummy_mode} ===")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    use_bf16 = device.type == "cuda"
    amp_dtype = get_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    model = _build_model(method=method, model_name=args.model_name, dummy_mode=args.dummy_mode, device=device)

    eval_loaders = [DataLoader(t["eval"], batch_size=args.batch_size, shuffle=False) for t in tasks]

    swr_buffer: HippocampalSWRBuffer | RandomReplayBuffer | None = None
    consolidator: SWRConsolidator | None = None
    sleep_optimizer: torch.optim.Optimizer | None = None

    if method == "dendritic_swr":
        assert isinstance(model, DendriticSWRModel)
        wake_optimizer = torch.optim.AdamW(model.wake_parameters(), lr=args.wake_lr, weight_decay=0.01)
        sleep_optimizer = torch.optim.AdamW(model.sleep_parameters(), lr=args.sleep_lr, weight_decay=0.01)
        swr_buffer = HippocampalSWRBuffer(
            capacity=args.buffer_capacity,
            priority_alpha=0.7,
            surprisal_z_thresh=0.25,
            seed=args.seed,
        )
        consolidator = SWRConsolidator(
            temperature=2.0,
            ce_weight=0.5,
            anchor_lambda=0.5,
            kl_converge_tol=0.01,
            noise_scale=0.015,
            max_grad_norm=0.5,
            reservoir_keep_ratio=0.25,
        )
    else:
        assert isinstance(model, StandardLoRABaseline)
        wake_optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.wake_lr, weight_decay=0.01)
        if method == "lora_replay":
            swr_buffer = RandomReplayBuffer(capacity=args.buffer_capacity, seed=args.seed)
            sleep_optimizer = torch.optim.AdamW(
                model.trainable_parameters(), lr=args.sleep_lr, weight_decay=0.01
            )

    start_task_id = 0
    start_step_in_task = 0
    global_step = 0
    best_method_ppl = float("inf")
    zero_shot_losses: list[float] = []
    loss_matrix: list[list[float]] = []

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

            if method == "dendritic_swr":
                assert isinstance(model, DendriticSWRModel)
                model.set_phase("wake")
                model.assert_gradient_isolation("wake")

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
                autocast_ctx = (
                    torch.amp.autocast("cuda", dtype=amp_dtype) if use_bf16 else nullcontext()
                )

                with autocast_ctx:
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                    ce_loss = _compute_causal_lm_loss(out.logits, input_ids, attention_mask)
                    loss = ce_loss
                    if method == "ewc":
                        assert isinstance(model, EWCBaseline)
                        loss = loss + model.ewc_penalty(ewc_lambda=args.ewc_lambda)

                scaler.scale(loss / float(args.grad_accum)).backward()
                accum_loss += float(ce_loss.detach().item())
                accum_count += 1

                if method == "dendritic_swr":
                    assert isinstance(swr_buffer, HippocampalSWRBuffer)
                    surprisals = swr_buffer.compute_episode_surprisal(out.logits, input_ids, attention_mask)
                    swr_buffer.add_batch(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        surprisals=surprisals,
                        task_id=task_id,
                        step=global_step,
                    )
                elif method == "lora_replay":
                    assert isinstance(swr_buffer, RandomReplayBuffer)
                    swr_buffer.add_batch(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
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
                        if method == "dendritic_swr"
                        else model.trainable_parameters()
                    )
                    scaler.unscale_(wake_optimizer)
                    torch.nn.utils.clip_grad_norm_(params_to_clip, 1.0)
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
                        completed_methods=completed_methods,
                        results_by_method=results_by_method,
                        task_id=task_id,
                        step_in_task=step_in_task,
                        global_step=global_step,
                        best_avg_ppl=best_method_ppl,
                        zero_shot_losses=zero_shot_losses,
                        loss_matrix=loss_matrix,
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
                        f"| swr_buf={len(swr_buffer) if swr_buffer is not None else 0}"
                    )

                if args.stop_after_steps > 0 and global_step >= args.stop_after_steps:
                    payload = _make_checkpoint_payload(
                        method=method,
                        model_name=args.model_name,
                        completed_methods=completed_methods,
                        results_by_method=results_by_method,
                        task_id=task_id,
                        step_in_task=step_in_task,
                        global_step=global_step,
                        best_avg_ppl=best_method_ppl,
                        zero_shot_losses=zero_shot_losses,
                        loss_matrix=loss_matrix,
                        model=model,
                        wake_optimizer=wake_optimizer,
                        sleep_optimizer=sleep_optimizer,
                        swr_buffer=swr_buffer,
                    )
                    atomic_torch_save(payload, latest_path)
                    logger.info(f"[{method}] Early stop requested at global_step={global_step}. Saved latest.pt.")
                    raise SystemExit(0)

            # End of task: Sleep consolidation or Fisher update
            if method == "dendritic_swr":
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
                # Reset wake optimizer momentum for refreshed apical parameters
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
            elif method == "lora_replay":
                assert isinstance(model, StandardLoRABaseline)
                assert isinstance(swr_buffer, RandomReplayBuffer) and sleep_optimizer is not None
                if len(swr_buffer) > 0:
                    model.train()
                    replay_losses: list[float] = []
                    for _ in range(args.sleep_steps):
                        rep_batch = swr_buffer.sample(batch_size=args.batch_size, device=device)
                        rep_ids = rep_batch["input_ids"]
                        rep_mask = rep_batch["attention_mask"]
                        autocast_ctx = (
                            torch.amp.autocast("cuda", dtype=amp_dtype) if use_bf16 else nullcontext()
                        )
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
                    append_jsonl(
                        {
                            "event": "replay_consolidation",
                            "method": method,
                            "task_id": task_id,
                            "domain": task["domain"],
                            "global_step": global_step,
                            "replay_loss_start": round(replay_losses[0], 6),
                            "replay_loss_end": round(replay_losses[-1], 6),
                            "replay_steps_run": len(replay_losses),
                            "cleared_items": cleared,
                            "retained_reservoir": len(swr_buffer),
                        },
                        metrics_path,
                    )
                    logger.info(
                        f"[{method}] Random replay after Task {task_id}: "
                        f"loss {replay_losses[0]:.4f} -> {replay_losses[-1]:.4f}, "
                        f"cleared={cleared}, retained={len(swr_buffer)}"
                    )

            # Evaluate across all tasks (dendrites OFF for dendritic_swr to test neocortical retention)
            if method == "dendritic_swr":
                assert isinstance(model, DendriticSWRModel)
                model.set_phase("eval")
                model.assert_gradient_isolation("eval")

            task_losses = evaluate_all_tasks(
                model=model,
                eval_loaders=eval_loaders,
                device=device,
                use_bf16=use_bf16,
                use_dendrites=False,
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
                f"[{method}] Post-Task {task_id} eval | avg_seen_ppl={avg_seen_ppl:.4f} "
                f"| losses={[round(x, 4) for x in task_losses]}"
            )

            if avg_seen_ppl < best_method_ppl:
                best_method_ppl = avg_seen_ppl
                method_best_path = checkpoint_dir / f"{method}_best.pt"
                best_payload = _make_checkpoint_payload(
                    method=method,
                    model_name=args.model_name,
                    completed_methods=completed_methods,
                    results_by_method=results_by_method,
                    task_id=task_id,
                    step_in_task=step_in_task,
                    global_step=global_step,
                    best_avg_ppl=best_method_ppl,
                    zero_shot_losses=zero_shot_losses,
                    loss_matrix=loss_matrix,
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

            # Save end-of-task checkpoint for seamless resume at next task
            end_task_payload = _make_checkpoint_payload(
                method=method,
                model_name=args.model_name,
                completed_methods=completed_methods,
                results_by_method=results_by_method,
                task_id=task_id + 1,
                step_in_task=0,
                global_step=global_step,
                best_avg_ppl=best_method_ppl,
                zero_shot_losses=zero_shot_losses,
                loss_matrix=loss_matrix,
                model=model,
                wake_optimizer=wake_optimizer,
                sleep_optimizer=sleep_optimizer,
                swr_buffer=swr_buffer,
            )
            atomic_torch_save(end_task_payload, latest_path)

    except Exception:
        # Emergency checkpoint on unexpected failure
        try:
            emergency_payload = _make_checkpoint_payload(
                method=method,
                model_name=args.model_name,
                completed_methods=completed_methods,
                results_by_method=results_by_method,
                task_id=active_state["task_id"],
                step_in_task=active_state["step_in_task"],
                global_step=active_state["global_step"],
                best_avg_ppl=best_method_ppl,
                zero_shot_losses=zero_shot_losses,
                loss_matrix=loss_matrix,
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
    summary["model_name"] = args.model_name
    summary["num_tasks"] = len(tasks)
    return summary, best_global_ppl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Dendritic-SWR and CL baselines.")
    parser.add_argument(
        "--method",
        type=str,
        default="all",
        choices=["dendritic_swr", "lora", "ewc", "lora_replay", "all"],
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
    parser.add_argument("--wake_lr", type=float, default=5e-4)
    parser.add_argument("--sleep_lr", type=float, default=1e-4)
    parser.add_argument("--ewc_lambda", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop_after_steps", type=int, default=0)
    return parser.parse_args()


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
            tasks = build_fineweb_edu_stream(
                tokenizer=tokenizer,
                cache_dir=checkpoint_dir / "data_cache",
                num_tasks=args.num_tasks,
                samples_per_task=args.samples_per_task,
                seq_len=args.seq_len,
                seed=args.seed,
                logger=logger,
            )

        methods_to_run = (
            ["dendritic_swr", "lora", "ewc"] if args.method == "all" else [args.method]
        )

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
