"""Qwen3.5 text models for nano_qwen.

Dense and MoE models use the same hybrid decoder with Gated DeltaNet and
gated GQA blocks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from nano_qwen.layers.activation import SiluAndMul
from nano_qwen.layers.attention import Attention
from nano_qwen.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nano_qwen.layers.gated_delta_net import GatedDeltaNet
from nano_qwen.layers.layernorm import GemmaRMSNorm, Qwen3_5MoERMSNorm
from nano_qwen.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from nano_qwen.layers.moe import Qwen3_5MoEMLP
from nano_qwen.layers.rotary_embedding import InterleavedMRoPE
from nano_qwen.quantization import QuantizationConfig
from nano_qwen.quantization.fp8 import project_shared_fp8_input
from nano_qwen.utils.context import get_context
from nano_qwen.utils.parallel_state import (
    get_tensor_parallel_global_rank,
    get_tensor_parallel_group,
    get_tensor_parallel_size,
)

if TYPE_CHECKING:
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig

    TextConfig = Qwen3_5TextConfig | Qwen3_5MoeTextConfig


def _rms_norm(config: TextConfig, width: int) -> GemmaRMSNorm:
    norm = (
        Qwen3_5MoERMSNorm
        if getattr(config, "model_type", None) == "qwen3_5_moe_text"
        else GemmaRMSNorm
    )
    return norm(width, eps=config.rms_norm_eps)


def _rope_config(config: TextConfig) -> tuple[float, float, list[int]]:
    """Read both current and early Qwen3.5 RoPE config layouts."""
    rope = getattr(config, "rope_parameters", None)
    if not isinstance(rope, dict):
        rope = getattr(config, "rope_scaling", None)
    if not isinstance(rope, dict):
        rope = {}

    base = rope.get("rope_theta", getattr(config, "rope_theta", 10_000_000.0))
    partial = rope.get(
        "partial_rotary_factor",
        getattr(config, "partial_rotary_factor", 0.25),
    )
    section = rope.get("mrope_section", [11, 11, 10])
    return float(base), float(partial), list(section)


class Qwen3_5Attention(nn.Module):
    """Qwen3.5 gated GQA.

    Unlike Qwen3, ``q_proj`` produces both query and per-query-head gate.
    Q/K are Gemma-style RMS-normalized before partial MRoPE, and the
    attention output is multiplied by ``sigmoid(gate)`` before ``o_proj``.
    """

    def __init__(
        self, config: TextConfig, layer_idx: int,
        quant_config: QuantizationConfig | None = None, prefix: str = "",
    ) -> None:
        super().__init__()
        del layer_idx  # Kept in the signature for parity with the HF model.

        tp_size = get_tensor_parallel_size()
        if config.num_attention_heads % tp_size:
            raise ValueError("num_attention_heads must be divisible by TP size")
        if config.num_key_value_heads % tp_size:
            raise ValueError("num_key_value_heads must be divisible by TP size")

        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        attention_bias = getattr(config, "attention_bias", False)

        # Checkpoint q_proj layout is [head, query | gate], so a contiguous
        # column-parallel shard owns complete local heads.
        self.q_proj = ColumnParallelLinear(
            config.hidden_size,
            2 * self.total_num_heads * self.head_dim,
            bias=attention_bias,
            quant_config=quant_config, prefix=f"{prefix}.q_proj",
        )
        self.k_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=attention_bias,
            quant_config=quant_config, prefix=f"{prefix}.k_proj",
        )
        self.v_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=attention_bias,
            quant_config=quant_config, prefix=f"{prefix}.v_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=attention_bias,
            quant_config=quant_config, prefix=f"{prefix}.o_proj",
        )
        self.q_norm = _rms_norm(config, self.head_dim)
        self.k_norm = _rms_norm(config, self.head_dim)

        rope_theta, partial_rotary_factor, mrope_section = _rope_config(config)
        self.rotary_emb = InterleavedMRoPE(
            head_size=self.head_dim,
            partial_rotary_factor=partial_rotary_factor,
            mrope_section=mrope_section,
            max_position_embeddings=config.max_position_embeddings,
            base=rope_theta,
        )
        self.attn = Attention(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            scale=self.scaling,
            num_kv_heads=self.num_kv_heads,
            # Automatic KV splitting depends on batch size and changes the
            # reduction rounding, which FP8 activation quantization amplifies.
            decode_num_splits=1 if quant_config is not None else 0,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        q_gate, key, value = project_shared_fp8_input(
            hidden_states, self.q_proj, self.k_proj, self.v_proj,
        )
        #把1维拼接拆成[token数，头数，2x头维度]，在使用dim=-1拆成query和gate两个部分
        q_gate = q_gate.view(-1, self.num_heads, 2 * self.head_dim)
        query, gate = q_gate.chunk(2, dim=-1)

        key = key.view(-1, self.num_kv_heads, self.head_dim)
        value = value.view(-1, self.num_kv_heads, self.head_dim)

        # Keep the compiled RMSNorm entry point rank-stable across prefill
        # and decode. The attention projections are 3-D, while the decoder
        # residual path is 2-D; flatten only this per-head norm and restore
        # the head dimension for RoPE/attention.
        query = self.q_norm(query.reshape(-1, self.head_dim)).reshape_as(query)
        key = self.k_norm(key.reshape(-1, self.head_dim)).reshape_as(key)
        query, key = self.rotary_emb(positions, query, key)

        attn_output = self.attn(query, key, value)
        attn_output = attn_output.reshape(-1, self.q_size)
        gate = gate.reshape(-1, self.q_size)
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)

    def forward_dense_pre(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return project_shared_fp8_input(
            hidden_states, self.q_proj, self.k_proj, self.v_proj,
        )

    def forward_core_from_dense(
        self,
        attention_pre: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
    ) -> torch.Tensor:
        q_gate, key, value = attention_pre
        q_gate = q_gate.view(-1, self.num_heads, 2 * self.head_dim)
        query, gate = q_gate.chunk(2, dim=-1)
        key = key.view(-1, self.num_kv_heads, self.head_dim)
        value = value.view(-1, self.num_kv_heads, self.head_dim)
        query = self.q_norm(query.reshape(-1, self.head_dim)).reshape_as(query)
        key = self.k_norm(key.reshape(-1, self.head_dim)).reshape_as(key)
        query, key = self.rotary_emb(positions, query, key)
        attn_output = self.attn(query, key, value)
        attn_output = attn_output.reshape(-1, self.q_size)
        gate = gate.reshape(-1, self.q_size)
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


class Qwen3_5MLP(nn.Module):

    def __init__(
        self, config: Qwen3_5TextConfig,
        quant_config: QuantizationConfig | None = None, prefix: str = "",
    ) -> None:
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"Qwen3.5 expects silu, got {config.hidden_act!r}")
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            bias=False,
            quant_config=quant_config, prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config, prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(hidden_states)))


class Qwen3_5DecoderLayer(nn.Module):

    def __init__(
        self, config: TextConfig, layer_idx: int,
        quant_config: QuantizationConfig | None = None, prefix: str = "",
    ) -> None:
        super().__init__()
        layer_types = getattr(config, "layer_types", None)
        if layer_types is None:
            interval = getattr(config, "full_attention_interval", 4)
            block_type = (
                "full_attention" if (layer_idx + 1) % interval == 0
                else "linear_attention"
            )
        else:
            block_type = layer_types[layer_idx]

        self.block_type = block_type
        if block_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(
                config, layer_idx, quant_config=quant_config, prefix=f"{prefix}.linear_attn",
            )
        elif block_type == "full_attention":
            self.self_attn = Qwen3_5Attention(
                config, layer_idx, quant_config=quant_config, prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Unsupported Qwen3.5 layer type: {block_type!r}")

        if getattr(config, "model_type", None) == "qwen3_5_moe_text":
            self.mlp = Qwen3_5MoEMLP(config)
        else:
            self.mlp = Qwen3_5MLP(config, quant_config=quant_config, prefix=f"{prefix}.mlp")
        self.input_layernorm = _rms_norm(config, config.hidden_size)
        self.post_attention_layernorm = _rms_norm(config, config.hidden_size)

    def _run_linear_attention(
        self,
        hidden_states: torch.Tensor,
        prefill_slices: list[tuple[int, int]] | None,
    ) -> torch.Tensor:
        """Adapt the runner's packed 2D tensors to GDN's [B, S, H] API.

        Prefill keeps requests separate (the chunk prefill kernel is
        per-request today); decode is fully batched: one GDN call for all
        rows, with ``state_indices`` routing each row to its persistent slot.
        """
        context = get_context()
        state_indices = context.state_indices

        if context.is_prefill:
            if prefill_slices is None:
                raise RuntimeError("prefill_slices are required for GDN prefill")
            if state_indices is None:
                raise RuntimeError(
                    "GDN prefill requires Context.state_indices"
                )
            # One GDN call handles all packed requests. cu_seqlens carries the
            # variable-length boundaries and state_indices routes each request
            # to its persistent recurrent/conv state slot.
            return self.linear_attn(hidden_states.unsqueeze(0)).squeeze(0)

        if state_indices is None:
            raise RuntimeError(
                "GDN decode requires Context.state_indices; "
                "ModelRunner must pass persistent request slots"
            )
        # Batched GDN decode: all rows in one layer call; each sequence's
        # conv/recurrent state is read/written through its own pool slot.
        return self.linear_attn(hidden_states.unsqueeze(1)).squeeze(1)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        prefill_slices: list[tuple[int, int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states, residual = self.forward_input(hidden_states, residual)
        hidden_states = self.forward_attention(
            positions,
            hidden_states,
            prefill_slices,
        )
        return self.forward_output(hidden_states, residual)

    def forward_input(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static segment before the variable-length attention operator."""
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states,
                residual,
            )
        return hidden_states, residual

    def forward_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        prefill_slices: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """Dynamic GDN or full-attention segment kept outside prefill graphs."""
        if self.block_type == "linear_attention":
            return self._run_linear_attention(
                hidden_states,
                prefill_slices,
            )
        return self.self_attn(positions, hidden_states)

    def forward_piecewise_pre(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ):
        """Graphable dense work before the attention core."""
        hidden_states, residual = self.forward_input(hidden_states, residual)
        if self.block_type == "linear_attention":
            attention_pre = self.linear_attn.forward_dense_pre(
                hidden_states,
            )
        else:
            attention_pre = self.self_attn.forward_dense_pre(hidden_states)
        return attention_pre, residual

    def forward_attention_core(
        self,
        attention_pre: tuple[torch.Tensor, ...],
        positions: torch.Tensor,
        prefill_slices: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """Eager attention core, ending just before the residual/MLP block."""
        if self.block_type == "linear_attention":
            output = self.linear_attn.forward_core_from_dense(attention_pre)
            return output.squeeze(0)
        return self.self_attn.forward_core_from_dense(
            attention_pre,
            positions,
        )

    def forward_output(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static segment after attention, suitable for token-size buckets."""
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states,
            residual,
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3_5Model(nn.Module):

    def __init__(
        self, config: TextConfig,
        quant_config: QuantizationConfig | None = None, prefix: str = "model",
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.layers = nn.ModuleList(
            Qwen3_5DecoderLayer(
                config, layer_idx, quant_config=quant_config,
                prefix=f"{prefix}.layers.{layer_idx}",
            )
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = _rms_norm(config, config.hidden_size)
        self.has_linear_attention = any(
            layer.block_type == "linear_attention" for layer in self.layers
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None

        prefill_slices = None
        context = get_context()
        if self.has_linear_attention and context.is_prefill:
            if context.cu_seqlens_q is None:
                raise RuntimeError("GDN prefill requires cu_seqlens_q")
            prefill_slices = context.prefill_slices
            if prefill_slices is None:
                raise RuntimeError(
                    "GDN prefill requires Python-side prefill_slices"
                )

        for layer in self.layers:
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                prefill_slices,
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3_5ForCausalLM(nn.Module):
    # Only MLP projections are physically packed in nano_qwen. Qwen3.5 keeps
    # q/k/v projections separate because q_proj also contains the query gate.
    packed_modules_mapping = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self, config: TextConfig,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.model = Qwen3_5Model(config, quant_config=quant_config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Return logits for every row; ModelRunner selects prefill tails.

        ``ParallelLMHead.forward`` performs that selection itself, but the
        current ModelRunner also does it in ``sample_tokens``. Computing the
        projection here keeps a single source of truth and matches the
        runner's existing pending-logits contract.
        """
        logits = F.linear(hidden_states, self.lm_head.weight)
        if self.lm_head.tp_size == 1:
            return logits

        gathered = (
            [torch.empty_like(logits) for _ in range(self.lm_head.tp_size)]
            if self.lm_head.tp_rank == 0
            else None
        )
        dist.gather(
            logits,
            gathered,
            dst=get_tensor_parallel_global_rank(0),
            group=get_tensor_parallel_group(),
        )
        return torch.cat(gathered, dim=-1) if gathered is not None else None


__all__ = [
    "Qwen3_5Attention",
    "Qwen3_5MLP",
    "Qwen3_5DecoderLayer",
    "Qwen3_5Model",
    "Qwen3_5ForCausalLM",
]
