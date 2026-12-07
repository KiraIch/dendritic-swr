"""Continual learning baselines: Standard LoRA and Elastic Weight Consolidation (EWC)."""

from __future__ import annotations

import math
import random
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.dendritic_layer import DummyCausalLM, _get_hidden_size, _get_transformer_layers
from src.utils.metrics import get_amp_dtype


class _LoRAMLPWrapper(nn.Module):
    """Wraps a frozen MLP with a Rank-4 parallel LoRA adapter."""

    def __init__(
        self,
        base_mlp: nn.Module,
        hidden_size: int,
        rank: int = 4,
        alpha: float = 8.0,
    ) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        for p in self.base_mlp.parameters():
            p.requires_grad_(False)

        self.lora_A = nn.Linear(hidden_size, rank, bias=False)
        self.lora_B = nn.Linear(rank, hidden_size, bias=False)
        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.02 / math.sqrt(hidden_size))
        nn.init.zeros_(self.lora_B.weight)
        self.scale = alpha / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_basal = self.base_mlp(x)
        h_lora = self.lora_B(self.lora_A(x.float())) * self.scale
        return (h_basal.float() + h_lora).to(h_basal.dtype)


class StandardLoRABaseline(nn.Module):
    """Frozen causal LM backbone with Rank-4 MLP LoRA adapters."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        dummy_mode: bool = False,
        torch_dtype: torch.dtype = torch.bfloat16,
        rank: int = 4,
        alpha: float = 8.0,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.dummy_mode = dummy_mode

        if dummy_mode:
            self.backbone: nn.Module = DummyCausalLM()
        else:
            from transformers import AutoModelForCausalLM

            self.backbone = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
            )

        for p in self.backbone.parameters():
            p.requires_grad_(False)

        hidden_size = _get_hidden_size(self.backbone)
        layers = _get_transformer_layers(self.backbone)

        self.adapter_layers = nn.ModuleList()
        for layer in layers:
            wrapped = _LoRAMLPWrapper(
                base_mlp=layer.mlp,
                hidden_size=hidden_size,
                rank=rank,
                alpha=alpha,
            )
            # Keep LoRA weights in float32 master precision; base_mlp remains in backbone dtype
            layer.mlp = wrapped
            self.adapter_layers.append(wrapped)

    def trainable_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for layer in self.adapter_layers:
            params.extend([layer.lora_A.weight, layer.lora_B.weight])
        return params

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> object:
        return self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=False,
        )

    def get_adapter_state_dict(self) -> dict[str, object]:
        state: dict[str, object] = {}
        for idx, layer in enumerate(self.adapter_layers):
            state[f"layer_{idx}.lora_A"] = layer.lora_A.weight.detach().cpu().clone()
            state[f"layer_{idx}.lora_B"] = layer.lora_B.weight.detach().cpu().clone()
        return state

    def load_adapter_state_dict(self, state: dict[str, object]) -> None:
        for idx, layer in enumerate(self.adapter_layers):
            a_key = f"layer_{idx}.lora_A"
            b_key = f"layer_{idx}.lora_B"
            if a_key in state:
                t = state[a_key]
                assert isinstance(t, torch.Tensor)
                layer.lora_A.weight.data.copy_(t.to(device=layer.lora_A.weight.device, dtype=layer.lora_A.weight.dtype))
            if b_key in state:
                t = state[b_key]
                assert isinstance(t, torch.Tensor)
                layer.lora_B.weight.data.copy_(t.to(device=layer.lora_B.weight.device, dtype=layer.lora_B.weight.dtype))


class EWCBaseline(StandardLoRABaseline):
    """Standard LoRA augmented with diagonal Fisher Elastic Weight Consolidation (EWC)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        dummy_mode: bool = False,
        torch_dtype: torch.dtype = torch.bfloat16,
        rank: int = 4,
        alpha: float = 8.0,
    ) -> None:
        super().__init__(
            model_name=model_name,
            dummy_mode=dummy_mode,
            torch_dtype=torch_dtype,
            rank=rank,
            alpha=alpha,
        )
        self.fisher_dict: dict[str, torch.Tensor] = {}
        self.prev_params_dict: dict[str, torch.Tensor] = {}

    def _named_trainable_params(self) -> list[tuple[str, nn.Parameter]]:
        items: list[tuple[str, nn.Parameter]] = []
        for idx, layer in enumerate(self.adapter_layers):
            items.append((f"layer_{idx}.lora_A", layer.lora_A.weight))
            items.append((f"layer_{idx}.lora_B", layer.lora_B.weight))
        return items

    def update_fisher(
        self,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device,
        max_batches: int = 32,
        use_bf16: bool = True,
    ) -> None:
        """Accumulate diagonal Fisher information in float32 over a task dataloader."""
        self.eval()
        named_params = self._named_trainable_params()
        accum: dict[str, torch.Tensor] = {
            name: torch.zeros_like(p, dtype=torch.float32, device=device) for name, p in named_params
        }
        use_amp = use_bf16 and device.type == "cuda"
        amp_dtype = get_amp_dtype(device)
        batches = 0

        for batch in dataloader:
            if batches >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            self.zero_grad(set_to_none=True)
            autocast_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
            )
            with autocast_ctx:
                out = self(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits[:, :-1, :].float()
                labels = input_ids[:, 1:]
                mask = attention_mask[:, 1:].float()
                token_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    reduction="none",
                ).view(labels.shape)
                loss = (token_loss * mask).sum() / mask.sum().clamp(min=1.0)

            loss.backward()
            for name, p in named_params:
                if p.grad is not None:
                    accum[name] += p.grad.detach().float().pow(2)
            batches += 1

        self.zero_grad(set_to_none=True)
        denom = float(max(1, batches))
        for name, p in named_params:
            fisher_new = (accum[name] / denom).detach().cpu()
            if name in self.fisher_dict:
                self.fisher_dict[name] = 0.5 * self.fisher_dict[name] + 0.5 * fisher_new
            else:
                self.fisher_dict[name] = fisher_new
            self.prev_params_dict[name] = p.detach().float().cpu().clone()

    def ewc_penalty(self, ewc_lambda: float = 100.0) -> torch.Tensor:
        """Compute quadratic EWC regularization penalty in float32."""
        device = next(self.adapter_layers.parameters()).device
        if not self.fisher_dict:
            return torch.tensor(0.0, device=device, dtype=torch.float32)

        penalty = torch.tensor(0.0, device=device, dtype=torch.float32)
        for name, p in self._named_trainable_params():
            if name not in self.fisher_dict:
                continue
            fisher = self.fisher_dict[name].to(device=device, dtype=torch.float32)
            prev = self.prev_params_dict[name].to(device=device, dtype=torch.float32)
            penalty = penalty + (fisher * (p.float() - prev).pow(2)).sum()
        return 0.5 * float(ewc_lambda) * penalty

    def get_adapter_state_dict(self) -> dict[str, object]:
        state = super().get_adapter_state_dict()
        state["fisher_dict"] = {k: v.clone() for k, v in self.fisher_dict.items()}
        state["prev_params_dict"] = {k: v.clone() for k, v in self.prev_params_dict.items()}
        return state

    def load_adapter_state_dict(self, state: dict[str, object]) -> None:
        super().load_adapter_state_dict(state)
        fisher = state.get("fisher_dict", {})
        prev = state.get("prev_params_dict", {})
        if isinstance(fisher, dict):
            self.fisher_dict = {k: v.clone() for k, v in fisher.items()}
        if isinstance(prev, dict):
            self.prev_params_dict = {k: v.clone() for k, v in prev.items()}


class RandomReplayBuffer:
    """Uniform random reservoir buffer (no surprisal gating) for LoRA+Replay ablation."""

    def __init__(self, capacity: int = 512, seed: int = 42) -> None:
        self.capacity = int(capacity)
        self.rng = random.Random(seed)
        self.seen: int = 0
        self.episodes: list[tuple[torch.Tensor, torch.Tensor, int]] = []

    def __len__(self) -> int:
        return len(self.episodes)

    def add_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, task_id: int) -> None:
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int32)
        mask_cpu = attention_mask.detach().to("cpu", dtype=torch.uint8)
        for i in range(ids_cpu.size(0)):
            self.seen += 1
            item = (ids_cpu[i].clone(), mask_cpu[i].clone(), int(task_id))
            if len(self.episodes) < self.capacity:
                self.episodes.append(item)
            else:
                j = self.rng.randrange(self.seen)
                if j < self.capacity:
                    self.episodes[j] = item

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        if not self.episodes:
            raise RuntimeError("Cannot sample from an empty RandomReplayBuffer.")
        k = min(batch_size, len(self.episodes))
        chosen = self.rng.choices(self.episodes, k=k)
        return {
            "input_ids": torch.stack([ep[0] for ep in chosen]).to(device=device, dtype=torch.long),
            "attention_mask": torch.stack([ep[1] for ep in chosen]).to(device=device, dtype=torch.long),
        }

    def prune_to_reservoir(self, keep_ratio: float = 0.25) -> int:
        total_before = len(self.episodes)
        target_keep = max(0, int(self.capacity * keep_ratio))
        if total_before == 0 or target_keep == 0:
            self.episodes.clear()
            return total_before

        by_task: dict[int, list[tuple[torch.Tensor, torch.Tensor, int]]] = {}
        for ep in self.episodes:
            by_task.setdefault(ep[2], []).append(ep)

        per_task = max(1, target_keep // len(by_task))
        retained: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        for tid in sorted(by_task.keys()):
            eps = by_task[tid]
            if len(eps) > per_task:
                retained.extend(self.rng.sample(eps, k=per_task))
            else:
                retained.extend(eps)

        if len(retained) > target_keep:
            retained = self.rng.sample(retained, k=target_keep)
        self.episodes = retained
        return total_before - len(self.episodes)

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "seen": self.seen,
            "rng_state": self.rng.getstate(),
            "episodes": [(ep[0], ep[1], ep[2]) for ep in self.episodes],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.capacity = int(state.get("capacity", self.capacity))
        self.seen = int(state.get("seen", 0))
        if "rng_state" in state:
            self.rng.setstate(state["rng_state"])
        self.episodes = [
            (ep[0].clone(), ep[1].clone(), int(ep[2])) for ep in state.get("episodes", [])
        ]
