"""Offline Sleep SWR Consolidation: KL distillation from apical-gated teacher to slow adapter."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
import torch.nn.functional as F

from src.models.dendritic_layer import DendriticSWRModel
from src.models.swr_buffer import HippocampalSWRBuffer
from src.utils.metrics import get_amp_dtype


class SWRConsolidator:
    """Distills episodic SWR memories from the wake dendritic teacher into slow neocortical weights."""

    def __init__(
        self,
        temperature: float = 2.0,
        ce_weight: float = 0.5,
        anchor_lambda: float = 0.5,
        kl_converge_tol: float = 0.01,
        noise_scale: float = 0.015,
        max_grad_norm: float = 0.5,
        reservoir_keep_ratio: float = 0.25,
        freeze_teacher: bool = True,
    ) -> None:
        self.temperature = float(temperature)
        self.ce_weight = float(ce_weight)
        self.anchor_lambda = float(anchor_lambda)
        self.kl_converge_tol = float(kl_converge_tol)
        self.noise_scale = float(noise_scale)
        self.max_grad_norm = float(max_grad_norm)
        self.reservoir_keep_ratio = float(reservoir_keep_ratio)
        self.freeze_teacher = bool(freeze_teacher)

    def consolidate(
        self,
        model: DendriticSWRModel,
        swr_buffer: Any,
        sleep_optimizer: torch.optim.Optimizer,
        sleep_steps: int,
        batch_size: int,
        device: torch.device,
        use_bf16: bool = True,
    ) -> dict[str, Any]:
        """Run sleep distillation, reset saturated dendritic branches, and clear the SWR buffer."""
        if len(swr_buffer) == 0:
            branches_reset = model.reset_saturated_dendrites()
            return {
                "sleep_kl_start": 0.0,
                "sleep_kl_end": 0.0,
                "sleep_steps_run": 0,
                "branches_reset": branches_reset,
                "cleared_items": 0,
                "retained_reservoir": 0,
            }

        model.set_phase("sleep")
        model.assert_gradient_isolation("sleep")
        model.train()

        # Snapshot stationary pre-sleep slow weights so Teacher does not co-drift with Student
        frozen_slow = model.snapshot_slow_weights()

        use_amp = use_bf16 and device.type == "cuda"
        amp_dtype = get_amp_dtype(device)
        sleep_scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        embed_layer = model.get_input_embeddings()
        min_steps_before_early_stop = max(5, sleep_steps // 4)

        kl_history: list[float] = []
        kl_start = 0.0
        kl_end = 0.0
        steps_run = 0

        for step_idx in range(sleep_steps):
            batch = swr_buffer.sample(batch_size=batch_size, device=device)
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            weights = batch.get(
                "weights",
                torch.ones(input_ids.size(0), device=device, dtype=torch.float32),
            )

            with torch.no_grad():
                base_embeds = embed_layer(input_ids)
                if hasattr(swr_buffer, "apply_counterfactual_perturbation"):
                    perturbed_embeds = swr_buffer.apply_counterfactual_perturbation(
                        base_embeds,
                        noise_scale=self.noise_scale,
                        mix_prob=0.0,
                    )
                else:
                    perturbed_embeds = base_embeds

            autocast_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
            )

            sleep_optimizer.zero_grad(set_to_none=True)

            # 1) Stationary Teacher + Student KL forward & backward (released before clean CE forward)
            teacher_ctx = model.teacher_mode(frozen_slow) if self.freeze_teacher else model.dendrites_enabled(True)
            with torch.no_grad(), teacher_ctx, autocast_ctx:
                teacher_out = model(
                    inputs_embeds=perturbed_embeds,
                    attention_mask=attention_mask,
                )
                teacher_logits = teacher_out.logits[:, :-1, :]

            with model.dendrites_enabled(False), autocast_ctx:
                student_out = model(
                    inputs_embeds=perturbed_embeds,
                    attention_mask=attention_mask,
                )
                student_logits = student_out.logits[:, :-1, :]

            t_temp = self.temperature
            log_p_s = F.log_softmax(student_logits.float() / t_temp, dim=-1)
            p_t = F.softmax(teacher_logits.float() / t_temp, dim=-1)

            shift_mask = attention_mask[:, 1:].float()  # [B, T-1]
            token_kl = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (t_temp**2)
            seq_kl = (token_kl * shift_mask).sum(dim=-1) / shift_mask.sum(dim=-1).clamp(min=1.0)
            kl_loss = (seq_kl * weights).mean()
            kl_val = float(kl_loss.detach().item())

            sleep_scaler.scale(kl_loss).backward()
            del teacher_out, teacher_logits, student_out, student_logits, log_p_s, p_t, token_kl, seq_kl, kl_loss

            # 2) Clean CE anchor + Pre-sleep slow-weight L2 anchor backward
            ce_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            if self.ce_weight > 0.0:
                with model.dendrites_enabled(False), autocast_ctx:
                    clean_out = model(input_ids=input_ids, attention_mask=attention_mask)
                    clean_logits = clean_out.logits[:, :-1, :]
                shift_labels = input_ids[:, 1:]
                vocab_size = clean_logits.size(-1)
                token_ce = F.cross_entropy(
                    clean_logits.float().reshape(-1, vocab_size),
                    shift_labels.reshape(-1),
                    reduction="none",
                ).view(shift_labels.shape)
                seq_ce = (token_ce * shift_mask).sum(dim=-1) / shift_mask.sum(dim=-1).clamp(min=1.0)
                ce_loss = (seq_ce * weights).mean()

            anchor_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            if self.anchor_lambda > 0.0:
                for layer, (w_a_prev, w_b_prev) in zip(model.dendritic_layers, frozen_slow):
                    anchor_loss = anchor_loss + (layer.slow_A.weight.float() - w_a_prev.float()).pow(2).sum()
                    anchor_loss = anchor_loss + (layer.slow_B.weight.float() - w_b_prev.float()).pow(2).sum()
                anchor_loss = 0.5 * self.anchor_lambda * anchor_loss

            aux_loss = self.ce_weight * ce_loss + anchor_loss
            if aux_loss.requires_grad:
                sleep_scaler.scale(aux_loss).backward()

            sleep_scaler.unscale_(sleep_optimizer)
            torch.nn.utils.clip_grad_norm_(model.sleep_parameters(), self.max_grad_norm)
            sleep_scaler.step(sleep_optimizer)
            sleep_scaler.update()
            if step_idx == 0:
                kl_start = kl_val
            kl_end = kl_val
            kl_history.append(kl_val)
            steps_run += 1

            if steps_run >= min_steps_before_early_stop and len(kl_history) >= 3:
                rolling_kl = sum(kl_history[-3:]) / 3.0
                if rolling_kl < self.kl_converge_tol:
                    break

        sleep_optimizer.zero_grad(set_to_none=True)
        branches_reset = model.reset_saturated_dendrites()
        cleared_items = swr_buffer.prune_to_reservoir(keep_ratio=self.reservoir_keep_ratio)

        return {
            "sleep_kl_start": round(kl_start, 6),
            "sleep_kl_end": round(kl_end, 6),
            "sleep_steps_run": steps_run,
            "branches_reset": branches_reset,
            "cleared_items": cleared_items,
            "retained_reservoir": len(swr_buffer),
        }
