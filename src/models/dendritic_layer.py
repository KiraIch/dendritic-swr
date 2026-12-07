"""Two-compartment dendritic FFN layer and Dendritic-SWR continual learning backbone."""

from __future__ import annotations

import math
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DummyMLP(nn.Module):
    """Compact SwiGLU-like MLP for dummy smoke tests."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DummyBlock(nn.Module):
    """Minimal causal Transformer block for local CPU smoke tests."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.mlp = _DummyMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(
            h,
            h,
            h,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class _DummyModelInner(nn.Module):
    """Container exposing .embed_tokens and .layers[l].mlp matching Qwen/Llama layout."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [_DummyBlock(hidden_size, intermediate_size, num_heads) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)


class DummyCausalLM(nn.Module):
    """Lightweight causal LM for fast CPU smoke testing without HuggingFace downloads."""

    def __init__(
        self,
        vocab_size: int = 256,
        hidden_size: int = 64,
        intermediate_size: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            model_type="dummy_causal_lm",
        )
        self.model = _DummyModelInner(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_heads=num_heads,
            num_layers=num_layers,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        **kwargs: object,
    ) -> SimpleNamespace:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            x = self.model.embed_tokens(input_ids)
        else:
            x = inputs_embeds

        seq_len = x.size(1)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0

        hidden_states = (x,) if output_hidden_states else None
        for layer in self.model.layers:
            x = layer(x, attn_mask=causal_mask, key_padding_mask=key_padding_mask)
            if output_hidden_states and hidden_states is not None:
                hidden_states = hidden_states + (x,)

        x = self.model.norm(x)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits, hidden_states=hidden_states)


def _causal_ema(x: torch.Tensor, window: int = 8, decay: float = 0.7) -> torch.Tensor:
    """Compute a strictly causal exponentially-weighted moving average over sequence dim.

    Computed in float32 to avoid bfloat16 precision loss and guarantee zero future leakage.
    """
    x_f32 = x.float()
    batch_size, seq_len, hidden_size = x_f32.shape
    weights = torch.tensor(
        [decay**k for k in range(window)],
        device=x.device,
        dtype=torch.float32,
    )
    weights = weights / weights.sum()

    # Pad on the left so position t only sees [t - window + 1 .. t]
    padded = F.pad(x_f32, (0, 0, window - 1, 0))
    acc = torch.zeros(batch_size, seq_len, hidden_size, device=x.device, dtype=torch.float32)
    for k in range(window):
        start = window - 1 - k
        acc = acc + weights[k] * padded[:, start : start + seq_len, :]
    return acc


class TwoCompartmentFFN(nn.Module):
    """Two-compartment pyramidal neuron FFN module.

    - Basal pathway: frozen pretrained MLP + Rank-4 neocortical slow-weight adapter.
    - Apical pathway: K=8 sparse Top-2 routed dendritic branches receiving causal context.
    - Coincidence gating: h_neo * (1 + alpha_bounded * tanh(h_apical)).
    """

    def __init__(
        self,
        base_mlp: nn.Module,
        hidden_size: int,
        num_branches: int = 8,
        top_k: int = 2,
        branch_dim: int = 32,
        slow_rank: int = 4,
        slow_alpha: float = 8.0,
        context_window: int = 8,
        context_decay: float = 0.7,
    ) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        for p in self.base_mlp.parameters():
            p.requires_grad_(False)

        self.hidden_size = hidden_size
        self.num_branches = num_branches
        self.top_k = top_k
        self.branch_dim = branch_dim
        self.slow_rank = slow_rank
        self.slow_scale = slow_alpha / float(slow_rank)
        self.context_window = context_window
        self.context_decay = context_decay
        self.use_dendrites = True
        self._override_slow: tuple[torch.Tensor, torch.Tensor] | None = None

        # Neocortical slow-weight adapter (Rank=4)
        self.slow_A = nn.Linear(hidden_size, slow_rank, bias=False)
        self.slow_B = nn.Linear(slow_rank, hidden_size, bias=False)
        nn.init.normal_(self.slow_A.weight, mean=0.0, std=0.02 / math.sqrt(hidden_size))
        nn.init.zeros_(self.slow_B.weight)

        # Apical dendritic compartment (K=8 sparse Top-2 routed branches)
        self.context_norm = nn.LayerNorm(hidden_size)
        self.router = nn.Linear(hidden_size, num_branches)
        self.branch_down = nn.Parameter(torch.empty(num_branches, hidden_size, branch_dim))
        self.branch_up = nn.Parameter(torch.zeros(num_branches, branch_dim, hidden_size))
        nn.init.normal_(self.branch_down, mean=0.0, std=0.02 / math.sqrt(hidden_size))
        self.alpha = nn.Parameter(torch.full((hidden_size,), 0.1))

        self.register_buffer("branch_usage", torch.zeros(num_branches, dtype=torch.float32))
        self.register_buffer("branch_steps", torch.zeros(num_branches, dtype=torch.float32))

    def slow_parameters(self) -> list[nn.Parameter]:
        """Return parameters belonging to the neocortical slow-weight adapter."""
        return [self.slow_A.weight, self.slow_B.weight]

    def apical_parameters(self) -> list[nn.Parameter]:
        """Return parameters belonging to the apical dendritic compartment."""
        return [
            self.context_norm.weight,
            self.context_norm.bias,
            self.router.weight,
            self.router.bias,
            self.branch_down,
            self.branch_up,
            self.alpha,
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_basal = self.base_mlp(x)
        if self._override_slow is not None:
            w_a, w_b = self._override_slow
            h_slow = F.linear(F.linear(x.float(), w_a.float()), w_b.float()) * self.slow_scale
        else:
            h_slow = self.slow_B(self.slow_A(x.float())) * self.slow_scale
        h_neo = (h_basal.float() + h_slow).to(h_basal.dtype)

        if not self.use_dendrites:
            return h_neo

        # Apical contextual expectation (causal EMA -> LayerNorm) in float32
        c_raw = _causal_ema(x, window=self.context_window, decay=self.context_decay)
        c = self.context_norm(c_raw).float()

        router_logits = F.linear(c, self.router.weight.float(), self.router.bias.float())
        top_vals, top_idx = torch.topk(router_logits, k=self.top_k, dim=-1)
        top_weights = torch.softmax(top_vals, dim=-1)  # [B, T, top_k]

        batch_size, seq_len, hidden_size = c.shape
        c_flat = c.reshape(-1, hidden_size)
        top_idx_flat = top_idx.reshape(-1, self.top_k)
        top_weights_flat = top_weights.reshape(-1, self.top_k)

        h_apical_flat = torch.zeros_like(c_flat)
        down_f32 = self.branch_down.float()
        up_f32 = self.branch_up.float()

        # Evaluate only selected Top-2 branches per token (out-of-place index_add for autograd safety)
        usage_counts = torch.zeros(self.num_branches, device=x.device, dtype=torch.float32)
        total_tokens = float(max(1, batch_size * seq_len))

        for k in range(self.num_branches):
            mask_k = top_idx_flat == k  # [B*T, top_k]
            if not mask_k.any():
                continue
            token_weight = (top_weights_flat * mask_k.float()).sum(dim=-1, keepdim=True)  # [B*T, 1]
            active_mask = token_weight.squeeze(-1) > 0
            active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            c_active = c_flat[active_indices]  # [N_k, H]
            w_active = token_weight[active_indices]  # [N_k, 1]

            hidden_k = F.silu(c_active @ down_f32[k])
            out_k = (hidden_k @ up_f32[k]) * w_active
            h_apical_flat = h_apical_flat.index_add(0, active_indices, out_k)
            usage_counts[k] = float(active_indices.numel()) / total_tokens

        h_apical = h_apical_flat.view(batch_size, seq_len, hidden_size)

        if self.training and self._override_slow is None:
            with torch.no_grad():
                self.branch_usage.mul_(0.95).add_(0.05 * usage_counts.to(self.branch_usage.device))
                self.branch_steps.add_((usage_counts > 0).float().to(self.branch_steps.device))

        # Bounded calcium coincidence gating in float32: h_neo * (1 + alpha * tanh(h_apical))
        alpha_bounded = 0.5 * torch.tanh(self.alpha.float())
        gate = 1.0 + alpha_bounded * torch.tanh(h_apical)
        h_out = (h_neo.float() * gate).to(h_neo.dtype)
        return h_out

    @torch.no_grad()
    def reset_saturated_branches(
        self,
        usage_threshold: float = 0.15,
        norm_threshold: float = 2.0,
    ) -> int:
        """Reset saturated apical branches after sleep consolidation to restore plasticity."""
        saturated: list[int] = []
        for k in range(self.num_branches):
            u = float(self.branch_usage[k].item())
            up_norm = float(self.branch_up[k].float().norm().item())
            if u >= usage_threshold or up_norm >= norm_threshold:
                saturated.append(k)

        if not saturated:
            # Always refresh the top-2 most-used branches after a full consolidation cycle
            _, top_used = torch.topk(self.branch_usage, k=min(self.top_k, self.num_branches))
            saturated = [int(idx.item()) for idx in top_used]

        std = 0.02 / math.sqrt(self.hidden_size)
        for k in saturated:
            self.branch_down[k].normal_(mean=0.0, std=std)
            self.branch_up[k].zero_()
            self.branch_usage[k] = 0.0
            self.branch_steps[k] = 0.0
        return len(saturated)


def _get_transformer_layers(backbone: nn.Module) -> nn.ModuleList:
    """Locate the Transformer block list on Qwen/Llama-style, VLM, or DummyCausalLM backbones."""
    if hasattr(backbone, "model"):
        if hasattr(backbone.model, "layers"):
            return backbone.model.layers
        if hasattr(backbone.model, "language_model") and hasattr(backbone.model.language_model, "layers"):
            return backbone.model.language_model.layers
    if hasattr(backbone, "transformer") and hasattr(backbone.transformer, "h"):
        return backbone.transformer.h
    raise AttributeError("Unsupported backbone architecture: could not locate Transformer layers.")


def _get_hidden_size(backbone: nn.Module) -> int:
    """Extract hidden_size from standard or nested text_config (e.g., Qwen3.5)."""
    cfg = backbone.config
    if hasattr(cfg, "hidden_size") and cfg.hidden_size is not None:
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise AttributeError("Could not locate hidden_size in backbone.config.")


class DendriticSWRModel(nn.Module):
    """Frozen pretrained LLM augmented with TwoCompartmentFFN layers."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        dummy_mode: bool = False,
        torch_dtype: torch.dtype = torch.bfloat16,
        num_branches: int = 8,
        top_k: int = 2,
        branch_dim: int = 32,
        slow_rank: int = 4,
        slow_alpha: float = 8.0,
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

        # Freeze entire pretrained backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        hidden_size = _get_hidden_size(self.backbone)
        layers = _get_transformer_layers(self.backbone)

        self.dendritic_layers: nn.ModuleList = nn.ModuleList()
        for layer in layers:
            wrapped = TwoCompartmentFFN(
                base_mlp=layer.mlp,
                hidden_size=hidden_size,
                num_branches=num_branches,
                top_k=top_k,
                branch_dim=branch_dim,
                slow_rank=slow_rank,
                slow_alpha=slow_alpha,
            )
            # Keep TwoCompartmentFFN trainable weights in float32 master precision; base_mlp stays in backbone dtype
            layer.mlp = wrapped
            self.dendritic_layers.append(wrapped)

        self.phase: str = "wake"
        self.set_phase("wake")

    @property
    def config(self) -> object:
        return self.backbone.config

    def get_input_embeddings(self) -> nn.Module:
        return self.backbone.get_input_embeddings()

    def wake_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for layer in self.dendritic_layers:
            params.extend(layer.apical_parameters())
        return params

    def sleep_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for layer in self.dendritic_layers:
            params.extend(layer.slow_parameters())
        return params

    def set_phase(self, phase: str) -> None:
        """Switch training phase with strict parameter gradient isolation."""
        if phase not in {"wake", "sleep", "eval"}:
            raise ValueError(f"Unknown phase '{phase}'. Expected 'wake', 'sleep', or 'eval'.")
        self.phase = phase

        # First freeze everything
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        if phase == "wake":
            for layer in self.dendritic_layers:
                layer.use_dendrites = True
                for p in layer.apical_parameters():
                    p.requires_grad_(True)
        elif phase == "sleep":
            for layer in self.dendritic_layers:
                layer.use_dendrites = True
                for p in layer.slow_parameters():
                    p.requires_grad_(True)
        else:
            for layer in self.dendritic_layers:
                layer.use_dendrites = False

    def assert_gradient_isolation(self, phase: str) -> None:
        """Verify that ONLY the intended parameter group has requires_grad=True."""
        wake_ids = {id(p) for p in self.wake_parameters()}
        sleep_ids = {id(p) for p in self.sleep_parameters()}

        for name, p in self.named_parameters():
            pid = id(p)
            if phase == "wake":
                expected = pid in wake_ids
            elif phase == "sleep":
                expected = pid in sleep_ids
            elif phase == "eval":
                expected = False
            else:
                raise ValueError(f"Unknown phase '{phase}'.")

            if p.requires_grad != expected:
                raise AssertionError(
                    f"Gradient isolation violation in phase '{phase}' for '{name}': "
                    f"requires_grad={p.requires_grad}, expected={expected}"
                )

    @contextmanager
    def dendrites_enabled(self, enabled: bool) -> Iterator[None]:
        """Temporarily toggle apical dendritic gating across all TwoCompartmentFFN layers."""
        prev_states = [layer.use_dendrites for layer in self.dendritic_layers]
        try:
            for layer in self.dendritic_layers:
                layer.use_dendrites = enabled
            yield
        finally:
            for layer, prev in zip(self.dendritic_layers, prev_states):
                layer.use_dendrites = prev

    def snapshot_slow_weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Capture stationary detached clones of neocortical slow weights before sleep."""
        return [
            (layer.slow_A.weight.detach().clone(), layer.slow_B.weight.detach().clone())
            for layer in self.dendritic_layers
        ]

    @contextmanager
    def teacher_mode(self, frozen_slow: list[tuple[torch.Tensor, torch.Tensor]]) -> Iterator[None]:
        """Run forward pass with dendrites ON and frozen pre-sleep slow weights."""
        prev_states = [layer.use_dendrites for layer in self.dendritic_layers]
        try:
            for layer, snap in zip(self.dendritic_layers, frozen_slow):
                layer.use_dendrites = True
                layer._override_slow = snap
            yield
        finally:
            for layer, prev in zip(self.dendritic_layers, prev_states):
                layer.use_dendrites = prev
                layer._override_slow = None

    def reset_saturated_dendrites(
        self,
        usage_threshold: float = 0.15,
        norm_threshold: float = 2.0,
    ) -> int:
        """Reset saturated apical branches across all layers."""
        total_reset = 0
        for layer in self.dendritic_layers:
            total_reset += layer.reset_saturated_branches(
                usage_threshold=usage_threshold,
                norm_threshold=norm_threshold,
            )
        return total_reset

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> object:
        return self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
            use_cache=False,
        )

    def get_adapter_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract only TwoCompartmentFFN trainable parameters and usage buffers."""
        state: dict[str, torch.Tensor] = {}
        for idx, layer in enumerate(self.dendritic_layers):
            prefix = f"layer_{idx}."
            for k, v in layer.state_dict().items():
                if not k.startswith("base_mlp."):
                    state[prefix + k] = v.detach().cpu().clone()
        return state

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Restore TwoCompartmentFFN trainable parameters and usage buffers."""
        for idx, layer in enumerate(self.dendritic_layers):
            prefix = f"layer_{idx}."
            layer_state = layer.state_dict()
            for k in list(layer_state.keys()):
                if not k.startswith("base_mlp.") and (prefix + k) in state:
                    layer_state[k] = state[prefix + k].to(
                        device=layer_state[k].device,
                        dtype=layer_state[k].dtype,
                    )
            layer.load_state_dict(layer_state, strict=True)
