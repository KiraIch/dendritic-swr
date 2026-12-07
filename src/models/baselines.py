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


class OLoRABaseline(StandardLoRABaseline):
    """Orthogonal LoRA (O-LoRA): penalizes subspace overlap with previous tasks' lora_A."""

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
        self.past_A_list: list[list[torch.Tensor]] = [[] for _ in self.adapter_layers]

    def commit_task_subspace(self) -> None:
        """Store detached clones of current task lora_A matrices on CPU."""
        for idx, layer in enumerate(self.adapter_layers):
            self.past_A_list[idx].append(layer.lora_A.weight.detach().float().cpu().clone())

    def orthogonal_penalty(self, orth_lambda: float = 0.5) -> torch.Tensor:
        """Compute Frobenius-norm subspace orthogonality penalty in float32."""
        device = next(self.adapter_layers.parameters()).device
        if not any(self.past_A_list):
            return torch.tensor(0.0, device=device, dtype=torch.float32)

        penalty = torch.tensor(0.0, device=device, dtype=torch.float32)
        for idx, layer in enumerate(self.adapter_layers):
            a_curr = layer.lora_A.weight.float()
            for a_prev_cpu in self.past_A_list[idx]:
                a_prev = a_prev_cpu.to(device=device, dtype=torch.float32)
                gram = a_curr @ a_prev.t()
                penalty = penalty + gram.pow(2).sum()
        return float(orth_lambda) * penalty

    def get_adapter_state_dict(self) -> dict[str, object]:
        state = super().get_adapter_state_dict()
        state["past_A_list"] = [[t.clone() for t in lst] for lst in self.past_A_list]
        return state

    def load_adapter_state_dict(self, state: dict[str, object]) -> None:
        super().load_adapter_state_dict(state)
        past = state.get("past_A_list")
        if isinstance(past, list):
            self.past_A_list = [[t.clone() for t in lst] for lst in past]


class SIBaseline(StandardLoRABaseline):
    """Synaptic Intelligence (SI): online path-integral quadratic regularization."""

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
        self.omega_importance: dict[str, torch.Tensor] = {}
        self.prev_task_params: dict[str, torch.Tensor] = {}
        self.omega_accum: dict[str, torch.Tensor] = {}
        self.task_start_params: dict[str, torch.Tensor] = {}

    def _named_trainable_params(self) -> list[tuple[str, nn.Parameter]]:
        items: list[tuple[str, nn.Parameter]] = []
        for idx, layer in enumerate(self.adapter_layers):
            items.append((f"layer_{idx}.lora_A", layer.lora_A.weight))
            items.append((f"layer_{idx}.lora_B", layer.lora_B.weight))
        return items

    def begin_task(self) -> None:
        """Snapshot task-start parameters and zero online path-integral accumulators."""
        for name, p in self._named_trainable_params():
            self.task_start_params[name] = p.detach().float().cpu().clone()
            self.omega_accum[name] = torch.zeros_like(p.detach(), dtype=torch.float32, device="cpu")

    def snapshot_step_params(self) -> dict[str, torch.Tensor]:
        """Capture current parameters on CPU before an optimizer step."""
        return {name: p.detach().float().cpu().clone() for name, p in self._named_trainable_params()}

    def accumulate_step(
        self,
        prev_step_params: dict[str, torch.Tensor],
        grads_snapshot: dict[str, torch.Tensor],
    ) -> None:
        """Update SI path integral: omega += -grad * (theta_new - theta_old)."""
        for name, p in self._named_trainable_params():
            if name not in grads_snapshot or name not in prev_step_params:
                continue
            delta = p.detach().float().cpu() - prev_step_params[name]
            self.omega_accum[name] += -grads_snapshot[name] * delta

    def end_task(self, damping: float = 1e-3) -> None:
        """Consolidate path integral into cumulative SI importance Omega."""
        for name, p in self._named_trainable_params():
            p_end = p.detach().float().cpu()
            p_start = self.task_start_params.get(name, p_end)
            delta_task = p_end - p_start
            contrib = self.omega_accum.get(name, torch.zeros_like(p_end)).clamp(min=0.0) / (
                delta_task.pow(2) + float(damping)
            )
            if name in self.omega_importance:
                self.omega_importance[name] = self.omega_importance[name] + contrib
            else:
                self.omega_importance[name] = contrib
            self.prev_task_params[name] = p_end.clone()

    def si_penalty(self, si_lambda: float = 1.0) -> torch.Tensor:
        """Compute quadratic SI penalty in float32."""
        device = next(self.adapter_layers.parameters()).device
        if not self.omega_importance:
            return torch.tensor(0.0, device=device, dtype=torch.float32)

        penalty = torch.tensor(0.0, device=device, dtype=torch.float32)
        for name, p in self._named_trainable_params():
            if name not in self.omega_importance:
                continue
            omega = self.omega_importance[name].to(device=device, dtype=torch.float32)
            prev = self.prev_task_params[name].to(device=device, dtype=torch.float32)
            penalty = penalty + (omega * (p.float() - prev).pow(2)).sum()
        return 0.5 * float(si_lambda) * penalty

    def get_adapter_state_dict(self) -> dict[str, object]:
        state = super().get_adapter_state_dict()
        state["omega_importance"] = {k: v.clone() for k, v in self.omega_importance.items()}
        state["prev_task_params"] = {k: v.clone() for k, v in self.prev_task_params.items()}
        state["omega_accum"] = {k: v.clone() for k, v in self.omega_accum.items()}
        state["task_start_params"] = {k: v.clone() for k, v in self.task_start_params.items()}
        return state

    def load_adapter_state_dict(self, state: dict[str, object]) -> None:
        super().load_adapter_state_dict(state)
        for attr in ("omega_importance", "prev_task_params", "omega_accum", "task_start_params"):
            val = state.get(attr)
            if isinstance(val, dict):
                setattr(self, attr, {k: v.clone() for k, v in val.items()})


class DERReplayBuffer:
    """Dark Experience Replay (DER++) buffer storing top-k logits alongside replay inputs."""

    def __init__(self, capacity: int = 512, topk_logits: int = 16, seed: int = 42) -> None:
        self.capacity = int(capacity)
        self.topk_logits = int(topk_logits)
        self.rng = random.Random(seed)
        self.seen: int = 0
        self.episodes: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self.episodes)

    @torch.no_grad()
    def add_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits: torch.Tensor,
        task_id: int,
    ) -> None:
        shift_logits = logits[:, :-1, :].float()
        top_vals, top_idx = torch.topk(
            shift_logits, k=min(self.topk_logits, shift_logits.size(-1)), dim=-1
        )
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int32)
        mask_cpu = attention_mask.detach().to("cpu", dtype=torch.uint8)
        vals_cpu = top_vals.clamp(-100.0, 100.0).detach().to("cpu", dtype=torch.float16)
        idx_cpu = top_idx.detach().to("cpu", dtype=torch.int32)

        for i in range(ids_cpu.size(0)):
            self.seen += 1
            ep = {
                "input_ids": ids_cpu[i].clone(),
                "attention_mask": mask_cpu[i].clone(),
                "topk_vals": vals_cpu[i].clone(),
                "topk_idx": idx_cpu[i].clone(),
                "task_id": int(task_id),
            }
            if len(self.episodes) < self.capacity:
                self.episodes.append(ep)
            else:
                j = self.rng.randrange(self.seen)
                if j < self.capacity:
                    self.episodes[j] = ep

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        if not self.episodes:
            raise RuntimeError("Cannot sample from an empty DERReplayBuffer.")
        k = min(batch_size, len(self.episodes))
        chosen = self.rng.choices(self.episodes, k=k)
        return {
            "input_ids": torch.stack([ep["input_ids"] for ep in chosen]).to(device=device, dtype=torch.long),
            "attention_mask": torch.stack([ep["attention_mask"] for ep in chosen]).to(
                device=device, dtype=torch.long
            ),
            "topk_vals": torch.stack([ep["topk_vals"] for ep in chosen]).to(device=device, dtype=torch.float32),
            "topk_idx": torch.stack([ep["topk_idx"] for ep in chosen]).to(device=device, dtype=torch.long),
        }

    def prune_to_reservoir(self, keep_ratio: float = 0.25) -> int:
        total_before = len(self.episodes)
        target_keep = max(0, int(self.capacity * keep_ratio))
        if total_before == 0 or target_keep == 0:
            self.episodes.clear()
            return total_before

        by_task: dict[int, list[dict[str, Any]]] = {}
        for ep in self.episodes:
            by_task.setdefault(int(ep["task_id"]), []).append(ep)

        per_task = max(1, target_keep // len(by_task))
        retained: list[dict[str, Any]] = []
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
            "topk_logits": self.topk_logits,
            "seen": self.seen,
            "rng_state": self.rng.getstate(),
            "episodes": [
                {
                    "input_ids": ep["input_ids"],
                    "attention_mask": ep["attention_mask"],
                    "topk_vals": ep["topk_vals"],
                    "topk_idx": ep["topk_idx"],
                    "task_id": ep["task_id"],
                }
                for ep in self.episodes
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.capacity = int(state.get("capacity", self.capacity))
        self.topk_logits = int(state.get("topk_logits", self.topk_logits))
        self.seen = int(state.get("seen", 0))
        if "rng_state" in state:
            self.rng.setstate(state["rng_state"])
        self.episodes = [
            {
                "input_ids": ep["input_ids"].clone(),
                "attention_mask": ep["attention_mask"].clone(),
                "topk_vals": ep["topk_vals"].clone(),
                "topk_idx": ep["topk_idx"].clone(),
                "task_id": int(ep["task_id"]),
            }
            for ep in state.get("episodes", [])
        ]
