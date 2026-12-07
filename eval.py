"""Evaluation utilities and standalone CLI for dendritic-swr checkpoints."""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.stream_dataset import build_fineweb_edu_stream, build_synthetic_stream
from src.models.baselines import (
    EWCBaseline,
    OLoRABaseline,
    SIBaseline,
    StandardLoRABaseline,
)
from src.models.dendritic_layer import DendriticSWRModel
from src.utils.metrics import compute_cl_metrics, get_amp_dtype
from src.utils.persistence import DEFAULT_DRIVE_DIR


@torch.no_grad()
def evaluate_on_task(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
    use_dendrites: bool = False,
) -> dict[str, float]:
    """Evaluate mean causal LM cross-entropy loss and Perplexity on a task dataloader."""
    model.eval()
    use_amp = use_bf16 and device.type == "cuda"
    amp_dtype = get_amp_dtype(device)
    autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()

    total_nll = 0.0
    total_tokens = 0.0

    dendrite_ctx = (
        model.dendrites_enabled(use_dendrites)
        if hasattr(model, "dendrites_enabled")
        else nullcontext()
    )

    with dendrite_ctx:
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with autocast_ctx:
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits[:, :-1, :].float()

            labels = input_ids[:, 1:]
            mask = attention_mask[:, 1:].float()
            token_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                reduction="none",
            ).view(labels.shape)

            total_nll += float((token_loss * mask).sum().item())
            total_tokens += float(mask.sum().item())

    mean_loss = total_nll / max(1.0, total_tokens)
    ppl = math.exp(min(mean_loss, 20.0))
    return {"loss": mean_loss, "ppl": ppl}


def evaluate_all_tasks(
    model: torch.nn.Module,
    eval_loaders: list[DataLoader],
    device: torch.device,
    use_bf16: bool = True,
    use_dendrites: bool = False,
) -> list[float]:
    """Evaluate a model across all tasks and return a list of per-task NLL losses."""
    losses: list[float] = []
    for loader in eval_loaders:
        res = evaluate_on_task(
            model=model,
            dataloader=loader,
            device=device,
            use_bf16=use_bf16,
            use_dendrites=use_dendrites,
        )
        losses.append(res["loss"])
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved dendritic-swr checkpoint.")
    parser.add_argument("--checkpoint_path", type=str, default=f"{DEFAULT_DRIVE_DIR}/best.pt")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--dummy_mode", action="store_true")
    parser.add_argument("--num_tasks", type=int, default=6)
    parser.add_argument("--samples_per_task", type=int, default=2000)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--use_dendrites", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    method = ckpt.get("current_method", ckpt.get("method", "dendritic_swr"))
    model_name = ckpt.get("model_name", args.model_name)

    dtype = get_amp_dtype(device)
    rank = int(ckpt.get("lora_rank", 4))
    if method.startswith("dendritic"):
        model: torch.nn.Module = DendriticSWRModel(
            model_name=model_name,
            dummy_mode=args.dummy_mode,
            torch_dtype=dtype,
        )
    elif method == "o_lora":
        model = OLoRABaseline(
            model_name=model_name,
            dummy_mode=args.dummy_mode,
            torch_dtype=dtype,
            rank=rank,
        )
    elif method == "si":
        model = SIBaseline(
            model_name=model_name,
            dummy_mode=args.dummy_mode,
            torch_dtype=dtype,
            rank=rank,
        )
    elif method in ("lora", "lora_replay", "lora_surprisal_replay", "lora_kl_replay", "lora_param_matched", "der"):
        model = StandardLoRABaseline(
            model_name=model_name,
            dummy_mode=args.dummy_mode,
            torch_dtype=dtype,
            rank=rank,
        )
    elif method == "ewc":
        model = EWCBaseline(
            model_name=model_name,
            dummy_mode=args.dummy_mode,
            torch_dtype=dtype,
            rank=rank,
        )
    else:
        raise ValueError(f"Unsupported method '{method}' in checkpoint.")

    model.load_adapter_state_dict(ckpt["adapter_state"])
    model.to(device)

    if args.dummy_mode:
        tasks = build_synthetic_stream(
            num_tasks=args.num_tasks,
            samples_per_task=args.samples_per_task,
            seq_len=args.seq_len,
        )
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        cache_dir = Path(args.checkpoint_path).parent / "data_cache"
        tasks = build_fineweb_edu_stream(
            tokenizer=tokenizer,
            cache_dir=cache_dir,
            num_tasks=args.num_tasks,
            samples_per_task=args.samples_per_task,
            seq_len=args.seq_len,
        )

    eval_loaders = [DataLoader(t["eval"], batch_size=args.batch_size, shuffle=False) for t in tasks]
    losses = evaluate_all_tasks(
        model=model,
        eval_loaders=eval_loaders,
        device=device,
        use_bf16=(device.type == "cuda"),
        use_dendrites=args.use_dendrites,
    )
    ppls = [math.exp(min(l, 20.0)) for l in losses]
    for idx, (t, l, p) in enumerate(zip(tasks, losses, ppls)):
        print(f"Task {idx} ({t['domain']}): loss={l:.4f}, ppl={p:.4f}")
    if "loss_matrix" in ckpt and "zero_shot_losses" in ckpt and len(ckpt["loss_matrix"]) == len(tasks):
        summary: dict[str, Any] = compute_cl_metrics(ckpt["loss_matrix"], ckpt["zero_shot_losses"])
        print("Saved CL Summary:", summary)


if __name__ == "__main__":
    main()
