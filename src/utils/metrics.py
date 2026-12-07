"""Continual learning metrics: BWT, FWT, Perplexity, forgetting rate, and VRAM reporting."""

from __future__ import annotations

import math
from typing import Any

import torch


def _safe_ppl(loss: float) -> float:
    """Compute perplexity with overflow clamping."""
    return math.exp(min(float(loss), 20.0))


def compute_cl_metrics(
    loss_matrix: list[list[float]],
    zero_shot_losses: list[float],
) -> dict[str, Any]:
    """Compute continual learning metrics from a T x T evaluation loss matrix.

    Args:
        loss_matrix: loss_matrix[i][j] is the eval loss on task j after finishing task i.
        zero_shot_losses: initial eval loss on each task j before any training.
    """
    num_tasks = len(loss_matrix)
    if num_tasks == 0:
        return {
            "avg_final_loss": 0.0,
            "avg_final_ppl": 1.0,
            "bwt_nll": 0.0,
            "bwt_ppl": 0.0,
            "fwt_nll": 0.0,
            "forgetting_rate_pct": 0.0,
            "loss_matrix": [],
            "ppl_matrix": [],
        }

    ppl_matrix = [[_safe_ppl(loss_matrix[i][j]) for j in range(num_tasks)] for i in range(num_tasks)]

    final_losses = loss_matrix[num_tasks - 1]
    final_ppls = ppl_matrix[num_tasks - 1]
    avg_final_loss = sum(final_losses) / num_tasks
    avg_final_ppl = sum(final_ppls) / num_tasks

    if num_tasks > 1:
        bwt_nll = sum(loss_matrix[j][j] - loss_matrix[num_tasks - 1][j] for j in range(num_tasks - 1)) / (
            num_tasks - 1
        )
        bwt_ppl = sum(ppl_matrix[j][j] - ppl_matrix[num_tasks - 1][j] for j in range(num_tasks - 1)) / (
            num_tasks - 1
        )
        fwt_nll = sum(zero_shot_losses[j] - loss_matrix[j - 1][j] for j in range(1, num_tasks)) / (
            num_tasks - 1
        )
        forgetting_rates = [
            max(0.0, (ppl_matrix[num_tasks - 1][j] - ppl_matrix[j][j]) / max(ppl_matrix[j][j], 1e-6)) * 100.0
            for j in range(num_tasks - 1)
        ]
        forgetting_rate_pct = sum(forgetting_rates) / len(forgetting_rates)
    else:
        bwt_nll = 0.0
        bwt_ppl = 0.0
        fwt_nll = 0.0
        forgetting_rate_pct = 0.0

    return {
        "avg_final_loss": round(avg_final_loss, 6),
        "avg_final_ppl": round(avg_final_ppl, 4),
        "bwt_nll": round(bwt_nll, 6),
        "bwt_ppl": round(bwt_ppl, 4),
        "fwt_nll": round(fwt_nll, 6),
        "forgetting_rate_pct": round(forgetting_rate_pct, 4),
        "loss_matrix": [[round(v, 6) for v in row] for row in loss_matrix],
        "ppl_matrix": [[round(v, 4) for v in row] for row in ppl_matrix],
    }


def get_amp_dtype(device: torch.device) -> torch.dtype:
    """Return bfloat16 on Ampere+/L4 CUDA, float16 on Turing/T4 CUDA, or float32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def get_peak_vram_gb() -> float:
    """Return peak allocated CUDA VRAM in GiB, or 0.0 if CUDA is unavailable."""
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024**3), 4)
    return 0.0


def format_comparison_table(results_by_method: dict[str, dict[str, Any]]) -> str:
    """Render a Markdown comparison table across evaluated methods."""
    headers = (
        "| Method | Avg Final PPL | BWT (NLL, ↑ better) | BWT (PPL) | "
        "Forgetting Rate (%) | FWT (NLL, ↑ better) | Peak VRAM (GB) | Wall-Clock (s) | Eval Params |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [headers, sep]
    ordered = [
        "dendritic_swr",
        "dendritic_random_replay",
        "dendritic_no_frozen_teacher",
        "dendritic_no_ce_anchor",
        "dendritic_no_l2_anchor",
        "dendritic_no_sleep",
        "lora_kl_replay",
        "lora_surprisal_replay",
        "lora_replay",
        "lora_param_matched",
        "o_lora",
        "der",
        "si",
        "lora",
        "ewc",
    ]
    keys = [k for k in ordered if k in results_by_method] + [
        k for k in results_by_method if k not in ordered
    ]

    for method in keys:
        m = results_by_method[method]
        wc = m.get("wall_clock_sec", "-")
        wc_str = f"{wc:.1f}" if isinstance(wc, (int, float)) else str(wc)
        ep = m.get("trainable_params_eval", "-")
        ep_str = f"{ep:,}" if isinstance(ep, int) else str(ep)
        rows.append(
            f"| `{method}` | {m.get('avg_final_ppl', 0.0):.4f} | "
            f"{m.get('bwt_nll', 0.0):+.4f} | {m.get('bwt_ppl', 0.0):+.4f} | "
            f"{m.get('forgetting_rate_pct', 0.0):.2f}% | "
            f"{m.get('fwt_nll', 0.0):+.4f} | {m.get('peak_vram_gb', 0.0):.3f} | "
            f"{wc_str} | {ep_str} |"
        )
    return "\n".join(rows)
