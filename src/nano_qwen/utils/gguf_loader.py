"""Load Qwen3.5 MoE text weights from GGUF without expanding remote experts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


_EXPERT_GATE_UP = ".mlp.experts.gate_up_proj"
_EXPERT_DOWN = ".mlp.experts.down_proj"
_SUPPORTED_TYPES = {"BF16", "F16", "F32", "MXFP4"}


@dataclass(frozen=True)
class _ExpertWeights:
    gate_up_param: str
    down_param: str
    gate_name: str | None
    up_name: str | None
    fused_gate_up_name: str | None
    down_name: str
    local_expert_ids: tuple[int, ...]
    num_experts: int
    intermediate_size: int
    hidden_size: int


def load_gguf_model(model: nn.Module, path: str) -> None:
    """Load a Qwen3.5 MoE GGUF into the model's rank-local parameter set.

    Shared text weights are converted to the model's runtime dtype. MXFP4
    expert tensors are dequantized one local expert at a time, so a process
    never materializes all 256 experts as BF16 on the host or device.
    """
    try:
        import gguf
    except ImportError as exc:
        raise RuntimeError(
            "GGUF loading requires the `gguf` package. Install the project dependencies."
        ) from exc

    reader = gguf.GGUFReader(path)
    arch = gguf.MODEL_ARCH.QWEN35MOE
    arch_name = gguf.MODEL_ARCH_NAMES[arch]
    metadata_arch = _metadata_value(reader, "general.architecture")
    if metadata_arch != arch_name:
        raise ValueError(
            f"Expected a {arch_name!r} GGUF, found {metadata_arch!r}"
        )

    num_layers = len(model.model.layers)
    metadata_layers = int(_metadata_value(reader, f"{arch_name}.block_count"))
    if metadata_layers < num_layers:
        raise ValueError(
            f"GGUF has {metadata_layers} layers but the configured model needs {num_layers}"
        )

    tensor_map = gguf.TensorNameMap(arch, num_layers)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    params = dict(model.named_parameters())
    modules = dict(model.named_modules())
    ordinary = []
    packed = []
    experts = []

    for name, param in params.items():
        if name.endswith(_EXPERT_GATE_UP):
            module = modules[name.rsplit(".", 1)[0]]
            prefix = name.removesuffix("gate_up_proj")
            gate_name = _mapped_name(
                tensor_map, f"{prefix}gate_proj.weight",
            )
            up_name = _mapped_name(
                tensor_map, f"{prefix}up_proj.weight",
            )
            fused_name = _mapped_name(tensor_map, f"{name}.weight")
            if fused_name in tensors:
                if gate_name in tensors or up_name in tensors:
                    raise ValueError(f"GGUF has both fused and split weights for {name}")
                gate_name = up_name = None
            elif gate_name not in tensors or up_name not in tensors:
                raise ValueError(
                    f"GGUF is missing routed expert gate/up tensors for {name}"
                )
            experts.append(_ExpertWeights(
                gate_up_param=name,
                down_param="",
                gate_name=gate_name if gate_name in tensors else None,
                up_name=up_name if up_name in tensors else None,
                fused_gate_up_name=fused_name if fused_name in tensors else None,
                down_name="",
                local_expert_ids=tuple(module.local_expert_ids),
                num_experts=module.num_experts,
                intermediate_size=param.shape[1] // 2,
                hidden_size=param.shape[2],
            ))
        elif name.endswith(".mlp.shared_expert.gate_up_proj.weight"):
            prefix = name.removesuffix("gate_up_proj.weight")
            gate_name = _mapped_name(tensor_map, f"{prefix}gate_proj.weight")
            up_name = _mapped_name(tensor_map, f"{prefix}up_proj.weight")
            if gate_name not in tensors or up_name not in tensors:
                raise ValueError(
                    f"GGUF is missing shared expert gate/up tensors for {name}"
                )
            width = param.shape[0] // 2
            expected_shape = (width, param.shape[1])
            _validate_tensor(tensors[gate_name], expected_shape, gate_name)
            _validate_tensor(tensors[up_name], expected_shape, up_name)
            packed.append((name, gate_name, up_name))
        elif name.endswith(_EXPERT_DOWN):
            module = modules[name.rsplit(".", 1)[0]]
            down_name = _mapped_name(tensor_map, f"{name}.weight")
            if down_name not in tensors:
                raise ValueError(f"GGUF is missing routed expert tensor {down_name!r}")
            experts.append(_ExpertWeights(
                gate_up_param="",
                down_param=name,
                gate_name=None,
                up_name=None,
                fused_gate_up_name=None,
                down_name=down_name,
                local_expert_ids=tuple(module.local_expert_ids),
                num_experts=module.num_experts,
                intermediate_size=param.shape[2],
                hidden_size=param.shape[1],
            ))
        else:
            source_name = name
            if name.endswith(".linear_attn.dt_bias"):
                source_name = name.removesuffix("dt_bias") + "dt_proj.bias"
            gguf_name = _mapped_name(tensor_map, source_name)
            if gguf_name not in tensors:
                raise ValueError(
                    f"GGUF has no tensor for model parameter {name!r} "
                    f"(looked for {gguf_name!r})"
                )
            expected_shape = tuple(param.shape)
            if name.endswith(".linear_attn.conv1d.weight"):
                expected_shape = expected_shape[:1] + expected_shape[2:]
            _validate_tensor(tensors[gguf_name], expected_shape, gguf_name)
            ordinary.append((name, gguf_name))

    for weights in experts:
        if weights.gate_up_param:
            _validate_routed_tensor(
                tensors[weights.gate_name] if weights.gate_name else None,
                tensors[weights.up_name] if weights.up_name else None,
                tensors[weights.fused_gate_up_name]
                if weights.fused_gate_up_name else None,
                weights,
            )
        else:
            _validate_expert_tensor(
                tensors[weights.down_name],
                (weights.num_experts, weights.hidden_size, weights.intermediate_size),
                weights.down_name,
            )

    for name, gguf_name in ordinary:
        param = params[name]
        tensor = tensors[gguf_name]
        value = _decode_tensor(gguf, tensor)
        if name.endswith(".linear_attn.conv1d.weight"):
            value = value.reshape(tuple(param.shape))
        if ".linear_attn." in name:
            layer_name = name.split(".linear_attn.", 1)[0] + ".linear_attn"
            value = _restore_gdn_order(value, name, modules[layer_name])
        if name.endswith(".linear_attn.A_log"):
            if np.any(value >= 0) or not np.isfinite(value).all():
                raise ValueError(f"Invalid converted GDN A_log tensor {gguf_name!r}")
            value = np.log(-value)
        elif name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
            value = value - 1.0
        value = np.ascontiguousarray(value.reshape(tuple(param.shape)))
        _copy_array(param, value)

    for name, gate_name, up_name in packed:
        param = params[name]
        gate = _decode_tensor(gguf, tensors[gate_name])
        up = _decode_tensor(gguf, tensors[up_name])
        value = np.ascontiguousarray(np.concatenate((gate, up), axis=0))
        _copy_array(param, value)

    for weights in experts:
        if weights.gate_up_param:
            param = params[weights.gate_up_param]
            for local_id, expert_id in enumerate(weights.local_expert_ids):
                if weights.fused_gate_up_name:
                    fused = _decode_expert(
                        gguf, tensors[weights.fused_gate_up_name], expert_id,
                    )
                    gate, up = fused.chunk(2, dim=0)
                else:
                    gate = _decode_expert(
                        gguf, tensors[weights.gate_name], expert_id,
                    )
                    up = _decode_expert(
                        gguf, tensors[weights.up_name], expert_id,
                    )
                param.data[local_id, :weights.intermediate_size].copy_(
                    gate.to(device=param.device, dtype=param.dtype)
                )
                param.data[local_id, weights.intermediate_size:].copy_(
                    up.to(device=param.device, dtype=param.dtype)
                )
        else:
            param = params[weights.down_param]
            for local_id, expert_id in enumerate(weights.local_expert_ids):
                value = _decode_expert(
                    gguf, tensors[weights.down_name], expert_id,
                )
                param.data[local_id].copy_(
                    value.to(device=param.device, dtype=param.dtype)
                )


def _metadata_value(reader, key: str):
    try:
        return reader.get_field(key).contents()
    except (KeyError, AttributeError) as exc:
        raise ValueError(f"GGUF is missing required metadata {key!r}") from exc


def _mapped_name(tensor_map, name: str) -> str:
    result = tensor_map.get_name(name, try_suffixes=(".weight", ".bias"))
    if result is None:
        raise ValueError(f"No Qwen3.5 MoE GGUF mapping for {name!r}")
    return result


def _validate_type(tensor, name: str) -> None:
    qtype = tensor.tensor_type.name
    if qtype not in _SUPPORTED_TYPES:
        raise ValueError(
            f"Unsupported GGUF tensor type {qtype} for {name!r}; "
            f"supported types are {', '.join(sorted(_SUPPORTED_TYPES))}"
        )


def _native_shape(tensor) -> tuple[int, ...]:
    return tuple(reversed(tuple(int(dim) for dim in tensor.shape)))


def _validate_tensor(tensor, expected_shape: tuple[int, ...], name: str) -> None:
    _validate_type(tensor, name)
    shape = _native_shape(tensor)
    if shape != expected_shape:
        raise ValueError(
            f"Invalid GGUF tensor {name!r}: expected {expected_shape}, got {shape}"
        )


def _validate_expert_tensor(
    tensor,
    expected_shape: tuple[int, int, int],
    name: str,
) -> None:
    _validate_type(tensor, name)
    shape = _native_shape(tensor)
    if shape != expected_shape:
        raise ValueError(
            f"Invalid GGUF expert tensor {name!r}: expected {expected_shape}, got {shape}"
        )


def _validate_routed_tensor(gate, up, fused, weights: _ExpertWeights) -> None:
    if fused is not None:
        _validate_expert_tensor(
            fused,
            (weights.num_experts, 2 * weights.intermediate_size, weights.hidden_size),
            weights.fused_gate_up_name,
        )
    else:
        expected_shape = (
            weights.num_experts, weights.intermediate_size, weights.hidden_size,
        )
        _validate_expert_tensor(gate, expected_shape, weights.gate_name)
        _validate_expert_tensor(up, expected_shape, weights.up_name)


def _decode_tensor(gguf, tensor) -> np.ndarray:
    if tensor.tensor_type.name == "BF16":
        encoded = np.array(tensor.data, copy=True, order="C").view(np.uint16)
        value = torch.from_numpy(encoded).view(torch.bfloat16).float().numpy()
    else:
        value = gguf.dequantize(tensor.data, tensor.tensor_type)
    return np.asarray(value, dtype=np.float32).reshape(_native_shape(tensor))


def _decode_expert(gguf, tensor, expert_id: int) -> torch.Tensor:
    native_shape = _native_shape(tensor)
    encoded = tensor.data[expert_id]
    if tensor.tensor_type.name == "BF16":
        encoded = np.array(encoded, copy=True, order="C").view(np.uint16)
        value = torch.from_numpy(encoded).view(torch.bfloat16).float().numpy()
    else:
        value = gguf.dequantize(encoded, tensor.tensor_type)
    return torch.from_numpy(
        np.ascontiguousarray(np.asarray(value, dtype=np.float32).reshape(native_shape[1:]))
    )


def _copy_array(param: nn.Parameter, value: np.ndarray) -> None:
    tensor = torch.from_numpy(np.array(value, copy=True, order="C")).to(
        device=param.device, dtype=param.dtype,
    )
    param.data.copy_(tensor)


def _restore_gdn_order(value: np.ndarray, name: str, layer) -> np.ndarray:
    num_k_heads = layer.num_k_heads
    num_v_heads = layer.num_v_heads
    if num_k_heads == num_v_heads:
        return value
    num_v_per_k = num_v_heads // num_k_heads

    if name.endswith(".in_proj_qkv.weight"):
        qk_size = 2 * layer.key_dim
        qk = value[:qk_size]
        v = _restore_v_head_order(
            value[qk_size:], 0, num_k_heads, num_v_per_k, layer.head_v_dim,
        )
        return np.concatenate((qk, v), axis=0)
    if name.endswith(".in_proj_z.weight"):
        return _restore_v_head_order(
            value, 0, num_k_heads, num_v_per_k, layer.head_v_dim,
        )
    if name.endswith((".in_proj_a.weight", ".in_proj_b.weight")):
        return _restore_v_head_order(value, 0, num_k_heads, num_v_per_k, 1)
    if name.endswith((".A_log", ".dt_bias")):
        return _restore_v_head_order(value, 0, num_k_heads, num_v_per_k, 1)
    if name.endswith(".conv1d.weight"):
        qk_size = 2 * layer.key_dim
        qk = value[:qk_size]
        v = _restore_v_head_order(
            value[qk_size:], 0, num_k_heads, num_v_per_k, layer.head_v_dim,
        )
        return np.concatenate((qk, v), axis=0)
    if name.endswith(".out_proj.weight"):
        return _restore_v_head_order(
            value, 1, num_k_heads, num_v_per_k, layer.head_v_dim,
        )
    return value


def _restore_v_head_order(
    value: np.ndarray,
    axis: int,
    num_k_heads: int,
    num_v_per_k: int,
    head_dim: int,
) -> np.ndarray:
    axis %= value.ndim
    shape = list(value.shape)
    expected = num_k_heads * num_v_per_k * head_dim
    if shape[axis] != expected:
        raise ValueError(
            f"Cannot restore GDN V-head order on axis {axis}: "
            f"expected {expected} values, got {shape[axis]}"
        )
    tiled_shape = shape[:axis] + [num_v_per_k, num_k_heads, head_dim] + shape[axis + 1:]
    restored = value.reshape(tiled_shape).swapaxes(axis, axis + 1)
    return np.ascontiguousarray(restored.reshape(shape))
