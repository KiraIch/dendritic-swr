"""Hippocampal Sharp-Wave Ripple (SWR) prioritized replay buffer and counterfactual perturbation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class SWREpisode:
    """Single stored episode on CPU memory."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    priority: float
    task_id: int
    step: int


class HippocampalSWRBuffer:
    """Priority-gated episodic memory buffer inspired by hippocampal sharp-wave ripples."""

    def __init__(
        self,
        capacity: int = 512,
        priority_alpha: float = 0.7,
        surprisal_z_thresh: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.capacity = int(capacity)
        self.priority_alpha = float(priority_alpha)
        self.surprisal_z_thresh = float(surprisal_z_thresh)
        self.rng = random.Random(seed)

        self.episodes: list[SWREpisode] = []
        self.count: int = 0
        self.mean_surprisal: float = 0.0
        self.m2_surprisal: float = 0.0

    def __len__(self) -> int:
        return len(self.episodes)

    def is_ready(self, min_samples: int = 8) -> bool:
        return len(self.episodes) >= min_samples

    def clear(self) -> None:
        self.episodes.clear()

    def prune_to_reservoir(self, keep_ratio: float = 0.25) -> int:
        """Retain a balanced cross-task reservoir of top-priority episodes after sleep."""
        total_before = len(self.episodes)
        target_keep = max(0, int(self.capacity * keep_ratio))
        if total_before == 0 or target_keep == 0:
            self.episodes.clear()
            return total_before

        by_task: dict[int, list[SWREpisode]] = {}
        for ep in self.episodes:
            by_task.setdefault(ep.task_id, []).append(ep)

        per_task = max(1, target_keep // len(by_task))
        retained: list[SWREpisode] = []
        for task_id in sorted(by_task.keys()):
            eps = sorted(by_task[task_id], key=lambda e: e.priority, reverse=True)
            retained.extend(eps[:per_task])

        if len(retained) > target_keep:
            retained = sorted(retained, key=lambda e: e.priority, reverse=True)[:target_keep]

        self.episodes = retained
        return total_before - len(self.episodes)

    def _update_stats(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean_surprisal
        self.mean_surprisal += delta / self.count
        delta2 = value - self.mean_surprisal
        self.m2_surprisal += delta * delta2

    def _std_surprisal(self) -> float:
        if self.count < 2:
            return 1.0
        var = max(self.m2_surprisal / (self.count - 1), 1e-6)
        return math.sqrt(var)

    @torch.no_grad()
    def compute_episode_surprisal(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-sequence prediction surprisal (mean NLL + 0.5 * top-25% NLL) in float32."""
        shift_logits = logits[:, :-1, :].float()
        shift_labels = input_ids[:, 1:]
        shift_mask = attention_mask[:, 1:].float()

        vocab_size = shift_logits.size(-1)
        token_loss = F.cross_entropy(
            shift_logits.reshape(-1, vocab_size),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(shift_labels.shape)

        token_loss = torch.nan_to_num(token_loss, nan=0.0, posinf=20.0, neginf=0.0)
        masked_loss = token_loss * shift_mask
        valid_counts = shift_mask.sum(dim=-1).clamp(min=1.0)
        mean_nll = masked_loss.sum(dim=-1) / valid_counts

        k = max(1, shift_labels.size(1) // 4)
        top_vals, _ = torch.topk(masked_loss, k=k, dim=-1)
        top25_nll = top_vals.mean(dim=-1)

        surprisal = mean_nll + 0.5 * top25_nll
        return torch.nan_to_num(surprisal, nan=0.0, posinf=30.0, neginf=0.0)

    def add_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        surprisals: torch.Tensor,
        task_id: int,
        step: int,
    ) -> int:
        """Admit high-surprisal episodes onto CPU storage, evicting lowest-priority items if full."""
        added = 0
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int32)
        mask_cpu = attention_mask.detach().to("cpu", dtype=torch.uint8)
        surp_cpu = surprisals.detach().to("cpu", dtype=torch.float32).tolist()

        warmup_limit = max(4, self.capacity // 4)

        for i, raw_s in enumerate(surp_cpu):
            s = float(raw_s)
            if not math.isfinite(s):
                continue

            std = self._std_surprisal()
            threshold = self.mean_surprisal + self.surprisal_z_thresh * std
            admit = (len(self.episodes) < warmup_limit) or (s >= threshold)
            self._update_stats(s)

            if not admit:
                continue

            ep = SWREpisode(
                input_ids=ids_cpu[i].clone(),
                attention_mask=mask_cpu[i].clone(),
                priority=max(s, 1e-4),
                task_id=int(task_id),
                step=int(step),
            )
            if len(self.episodes) >= self.capacity:
                min_idx = min(range(len(self.episodes)), key=lambda idx: self.episodes[idx].priority)
                if ep.priority > self.episodes[min_idx].priority:
                    self.episodes[min_idx] = ep
                    added += 1
            else:
                self.episodes.append(ep)
                added += 1

        return added

    def sample(self, batch_size: int, device: torch.device) -> dict[str, Any]:
        """Prioritized SWR replay sampling with normalized importance weights."""
        if not self.episodes:
            raise RuntimeError("Cannot sample from an empty HippocampalSWRBuffer.")

        n = len(self.episodes)
        actual_bs = min(batch_size, n)
        raw_probs = [max(ep.priority, 1e-4) ** self.priority_alpha for ep in self.episodes]
        total_p = sum(raw_probs)
        probs = [p / total_p for p in raw_probs]

        chosen_indices = self.rng.choices(range(n), weights=probs, k=actual_bs)

        input_ids = torch.stack([self.episodes[i].input_ids for i in chosen_indices]).to(
            device=device, dtype=torch.long
        )
        attention_mask = torch.stack([self.episodes[i].attention_mask for i in chosen_indices]).to(
            device=device, dtype=torch.long
        )

        # Importance-sampling weights normalized to max=1.0
        selected_probs = torch.tensor(
            [max(probs[i], 1e-8) for i in chosen_indices],
            device=device,
            dtype=torch.float32,
        )
        weights = (1.0 / (n * selected_probs)).pow(0.5)
        weights = weights / weights.max().clamp(min=1e-6)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "weights": weights,
            "indices": chosen_indices,
        }

    def apply_counterfactual_perturbation(
        self,
        embeds: torch.Tensor,
        noise_scale: float = 0.015,
        mix_prob: float = 0.0,
    ) -> torch.Tensor:
        """Apply latent counterfactual perturbation in float32 and cast back to embeds.dtype."""
        orig_dtype = embeds.dtype
        e_f32 = embeds.float()
        std = e_f32.std(dim=(0, 1), keepdim=True).clamp(min=1e-4)
        perturbed = e_f32 + (noise_scale * std) * torch.randn_like(e_f32)

        if e_f32.size(0) > 1 and self.rng.random() < mix_prob:
            rolled = torch.roll(e_f32, shifts=1, dims=0)
            lam = 0.1
            perturbed = (1.0 - lam) * perturbed + lam * rolled

        return perturbed.to(dtype=orig_dtype)

    def state_dict(self) -> dict[str, Any]:
        """Serialize buffer contents and statistics for atomic checkpointing."""
        return {
            "capacity": self.capacity,
            "priority_alpha": self.priority_alpha,
            "surprisal_z_thresh": self.surprisal_z_thresh,
            "rng_state": self.rng.getstate(),
            "count": self.count,
            "mean_surprisal": self.mean_surprisal,
            "m2_surprisal": self.m2_surprisal,
            "episodes": [
                {
                    "input_ids": ep.input_ids,
                    "attention_mask": ep.attention_mask,
                    "priority": ep.priority,
                    "task_id": ep.task_id,
                    "step": ep.step,
                }
                for ep in self.episodes
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore buffer contents and statistics from a checkpoint."""
        self.capacity = int(state.get("capacity", self.capacity))
        self.priority_alpha = float(state.get("priority_alpha", self.priority_alpha))
        self.surprisal_z_thresh = float(state.get("surprisal_z_thresh", self.surprisal_z_thresh))
        if "rng_state" in state:
            self.rng.setstate(state["rng_state"])
        self.count = int(state.get("count", 0))
        self.mean_surprisal = float(state.get("mean_surprisal", 0.0))
        self.m2_surprisal = float(state.get("m2_surprisal", 0.0))
        self.episodes = [
            SWREpisode(
                input_ids=ep["input_ids"].clone(),
                attention_mask=ep["attention_mask"].clone(),
                priority=float(ep["priority"]),
                task_id=int(ep["task_id"]),
                step=int(ep["step"]),
            )
            for ep in state.get("episodes", [])
        ]
