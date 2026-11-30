from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import numpy as np
from safetensors.torch import save_file
from transformers import AutoConfig

from nano_qwen.models.qwen3_5 import Qwen3_5ForCausalLM
from nano_qwen.utils.loader import load_model


EXPERT_UP = "model.language_model.layers.0.mlp.experts.2.up_proj.weight"
EMBEDDING = "model.language_model.embed_tokens.weight"


@pytest.fixture
def moe_checkpoint():
    config = AutoConfig.for_model(
        "qwen3_5_moe_text", hidden_size=128, vocab_size=256,
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=128,
        linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=128, linear_value_head_dim=128,
        num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=16,
        max_position_embeddings=128, tie_word_embeddings=True, dtype=torch.bfloat16,
    )
    model = _make_model(config)

    expected = {}
    source = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.zero_()
            if name == "lm_head.weight":
                continue
            tensor = torch.randn(param.shape, dtype=torch.bfloat16)
            expected[name] = tensor
            key = name.replace("model.", "model.language_model.", 1)
            if name.endswith(".experts.gate_up_proj"):
                prefix = key.removesuffix(".gate_up_proj")
                for expert_id, expert in enumerate(tensor):
                    gate, up = expert.chunk(2, dim=0)
                    source[f"{prefix}.{expert_id}.gate_proj.weight"] = gate.clone()
                    source[f"{prefix}.{expert_id}.up_proj.weight"] = up.clone()
            elif name.endswith(".experts.down_proj"):
                prefix = key.removesuffix(".down_proj")
                for expert_id, expert in enumerate(tensor):
                    source[f"{prefix}.{expert_id}.down_proj.weight"] = expert.clone()
            elif name.endswith(".shared_expert.gate_up_proj.weight"):
                gate, up = tensor.chunk(2, dim=0)
                source[key.replace("gate_up_proj", "gate_proj")] = gate.clone()
                source[key.replace("gate_up_proj", "up_proj")] = up.clone()
            else:
                source[key] = tensor
    return model, source, expected, config


def _make_model(config, expert_rank=0, expert_size=1):
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with (
            patch.object(dist, "get_rank", return_value=0),
            patch.object(dist, "get_world_size", return_value=1),
            patch("nano_qwen.layers.moe.get_expert_parallel_rank", return_value=expert_rank),
            patch("nano_qwen.layers.moe.get_expert_parallel_size", return_value=expert_size),
        ):
            model = Qwen3_5ForCausalLM(config)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        return model
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.mark.parametrize("explicit_head", [False, True])
def test_loads_moe_checkpoint_across_shards(tmp_path, moe_checkpoint, explicit_head):
    model, source, expected, _ = moe_checkpoint
    if explicit_head:
        source["lm_head.weight"] = source[EMBEDDING].clone()
    entries = list(source.items())
    save_file(dict(entries[::2]), tmp_path / "model-00001-of-00002.safetensors")
    save_file(dict(entries[1::2]), tmp_path / "model-00002-of-00002.safetensors")

    load_model(model, str(tmp_path))

    params = dict(model.named_parameters())
    for name, tensor in expected.items():
        torch.testing.assert_close(params[name], tensor.to(params[name].dtype), rtol=0, atol=0)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()


@pytest.mark.parametrize("fault", ["missing", "shape", "dtype"])
def test_rejects_invalid_expert_slice_before_copying(tmp_path, moe_checkpoint, fault):
    model, source, _, _ = moe_checkpoint
    expert = source.pop(EXPERT_UP)
    if fault == "shape":
        source[EXPERT_UP] = expert[:1].clone()
    elif fault == "dtype":
        source[EXPERT_UP] = expert.float()
    save_file(source, tmp_path / "model.safetensors")

    match = "Missing.*up_proj" if fault == "missing" else "Invalid MoE tensor.*up_proj"
    with pytest.raises(ValueError, match=match):
        load_model(model, str(tmp_path))
    assert all(param.count_nonzero().item() == 0 for param in model.parameters())


def test_rejects_duplicate_normalized_keys(tmp_path, moe_checkpoint):
    model, source, _, _ = moe_checkpoint
    save_file(source, tmp_path / "model-00001-of-00002.safetensors")
    alias = EXPERT_UP.replace("model.language_model.", "model.", 1)
    save_file({alias: source[EXPERT_UP]}, tmp_path / "model-00002-of-00002.safetensors")

    with pytest.raises(ValueError, match="Duplicate MoE checkpoint tensor.*up_proj"):
        load_model(model, str(tmp_path))


def test_rejects_conflicting_tied_head(tmp_path, moe_checkpoint):
    model, source, _, _ = moe_checkpoint
    source["lm_head.weight"] = torch.zeros_like(source[EMBEDDING])
    save_file(source, tmp_path / "model.safetensors")

    with pytest.raises(ValueError, match="Tied embedding and lm_head checkpoint tensors disagree"):
        load_model(model, str(tmp_path))


def test_ep2_loads_complete_checkpoint_into_contiguous_local_experts(
    tmp_path, moe_checkpoint,
):
    _, source, expected, config = moe_checkpoint
    save_file(source, tmp_path / "model.safetensors")

    owned_experts = []
    for expert_rank in range(2):
        model = _make_model(config, expert_rank=expert_rank, expert_size=2)
        load_model(model, str(tmp_path))
        experts = model.model.layers[0].mlp.experts
        assert experts.local_expert_ids == tuple(range(expert_rank * 2, expert_rank * 2 + 2))
        owned_experts.extend(experts.local_expert_ids)

        params = dict(model.named_parameters())
        for name, tensor in expected.items():
            if name.endswith(".experts.gate_up_proj"):
                global_ids = experts.local_expert_ids
                expected_local = tensor[list(global_ids)]
            elif name.endswith(".experts.down_proj"):
                global_ids = experts.local_expert_ids
                expected_local = tensor[list(global_ids)]
            else:
                expected_local = tensor
            torch.testing.assert_close(
                params[name], expected_local.to(params[name].dtype), rtol=0, atol=0,
            )

    assert sorted(owned_experts) == list(range(config.num_experts))


def test_ep2_loader_validates_unowned_expert_before_copying(tmp_path, moe_checkpoint):
    _, source, _, config = moe_checkpoint
    source.pop("model.language_model.layers.0.mlp.experts.3.down_proj.weight")
    save_file(source, tmp_path / "model.safetensors")
    model = _make_model(config, expert_rank=0, expert_size=2)

    with pytest.raises(ValueError, match="Missing.*down_proj"):
        load_model(model, str(tmp_path))
    assert all(param.count_nonzero().item() == 0 for param in model.parameters())


def test_ep2_routed_outputs_sum_to_single_rank_output(moe_checkpoint):
    _, _, expected, config = moe_checkpoint
    reference = _make_model(config)
    with torch.no_grad():
        reference_experts = reference.model.layers[0].mlp.experts
        reference_experts.gate_up_proj.copy_(expected["model.layers.0.mlp.experts.gate_up_proj"])
        reference_experts.down_proj.copy_(expected["model.layers.0.mlp.experts.down_proj"])

    hidden_states = torch.randn(5, config.hidden_size, dtype=torch.bfloat16)
    expert_ids = torch.tensor([[0, 2], [1, 3], [3, 0], [2, 1], [1, 2]])
    expert_weights = torch.tensor(
        [[0.2, 0.8], [0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.1, 0.9]],
        dtype=torch.bfloat16,
    )
    expected_output = reference.model.layers[0].mlp.experts.forward_eager(
        hidden_states, expert_ids, expert_weights,
    )

    rank_outputs = []
    with patch("nano_qwen.layers.moe.all_reduce_expert_parallel", side_effect=lambda value: value):
        for expert_rank in range(2):
            model = _make_model(config, expert_rank=expert_rank, expert_size=2)
            experts = model.model.layers[0].mlp.experts
            global_ids = experts.local_expert_ids
            with torch.no_grad():
                experts.gate_up_proj.copy_(
                    expected["model.layers.0.mlp.experts.gate_up_proj"][list(global_ids)]
                )
                experts.down_proj.copy_(
                    expected["model.layers.0.mlp.experts.down_proj"][list(global_ids)]
                )
            rank_outputs.append(
                experts.forward_eager(hidden_states, expert_ids, expert_weights)
            )

    torch.testing.assert_close(
        rank_outputs[0] + rank_outputs[1], expected_output, rtol=0.02, atol=1e-2,
    )


def test_gguf_loads_local_mxfp4_experts_and_restores_qwen35_layout(
    tmp_path, moe_checkpoint,
):
    gguf = pytest.importorskip("gguf")
    _, _, expected, config = moe_checkpoint
    path = tmp_path / "synthetic-qwen35moe.gguf"
    writer = gguf.GGUFWriter(str(path), "qwen35moe")
    writer.add_block_count(config.num_hidden_layers)
    tensor_map = gguf.TensorNameMap(
        gguf.MODEL_ARCH.QWEN35MOE, config.num_hidden_layers,
    )
    quantized_experts = {}
    encoded_experts = {}
    expected_f16 = {}

    for name, tensor in expected.items():
        if name.endswith(".experts.gate_up_proj"):
            prefix = name.removesuffix("gate_up_proj")
            value = tensor.float().numpy().reshape(
                config.num_experts, 2 * config.moe_intermediate_size, config.hidden_size,
            )
            gate, up = np.split(value, 2, axis=1)
            for projection, value in (("gate_proj", gate), ("up_proj", up)):
                key = f"{prefix}{projection}.weight"
                qdata = gguf.quantize(
                    value.reshape(-1, value.shape[-1]),
                    gguf.GGMLQuantizationType.MXFP4,
                )
                gguf_name = tensor_map.get_name(key, try_suffixes=(".weight",))
                encoded = qdata.reshape(value.shape[0], value.shape[1], -1).copy()
                writer.add_tensor(
                    gguf_name, encoded,
                    raw_dtype=gguf.GGMLQuantizationType.MXFP4,
                )
                quantized_experts[(name, projection)] = gguf.dequantize(
                    qdata, gguf.GGMLQuantizationType.MXFP4,
                ).reshape(value.shape)
                encoded_experts[gguf_name] = encoded
        elif name.endswith(".experts.down_proj"):
            value = tensor.float().numpy()
            qdata = gguf.quantize(
                value.reshape(-1, value.shape[-1]),
                gguf.GGMLQuantizationType.MXFP4,
            )
            gguf_name = tensor_map.get_name(f"{name}.weight", try_suffixes=(".weight",))
            writer.add_tensor(
                gguf_name, qdata.reshape(value.shape[0], value.shape[1], -1),
                raw_dtype=gguf.GGMLQuantizationType.MXFP4,
            )
            quantized_experts[(name, "down_proj")] = gguf.dequantize(
                qdata, gguf.GGMLQuantizationType.MXFP4,
            ).reshape(value.shape)
        elif name.endswith(".mlp.shared_expert.gate_up_proj.weight"):
            gate, up = np.split(tensor.float().numpy(), 2, axis=0)
            prefix = name.removesuffix("gate_up_proj.weight")
            for projection, value in (("gate_proj", gate), ("up_proj", up)):
                gguf_name = tensor_map.get_name(
                    f"{prefix}{projection}.weight", try_suffixes=(".weight",),
                )
                writer.add_tensor(
                    gguf_name, np.ascontiguousarray(value, dtype=np.float32),
                )
        else:
            value = tensor.float().numpy()
            source_name = name
            if name.endswith(".linear_attn.dt_bias"):
                source_name = name.removesuffix("dt_bias") + "dt_proj.bias"
            if name.endswith(".linear_attn.A_log"):
                value = -np.exp(value)
                expected_value = np.log(-value.astype(np.float16).astype(np.float32))
            elif name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
                value = value + 1.0
                expected_value = value.astype(np.float16).astype(np.float32) - 1.0
            else:
                expected_value = value.astype(np.float16).astype(np.float32)
            if name != "model.embed_tokens.weight":
                expected_f16[name] = torch.from_numpy(
                    np.ascontiguousarray(expected_value)
                    )

            if ".linear_attn." in name:
                module_name = name.rsplit(".", 1)[0]
                layer_id = int(module_name.split(".layers.", 1)[1].split(".", 1)[0])
                if config.layer_types[layer_id] == "linear_attention":
                    num_k_heads = config.linear_num_key_heads
                    num_v_per_k = config.linear_num_value_heads // num_k_heads
                    head_v_dim = config.linear_value_head_dim

                    def reorder(value, axis, head_dim):
                        axis %= value.ndim
                        shape = list(value.shape)
                        split_shape = (
                            shape[:axis] + [num_k_heads, num_v_per_k, head_dim]
                            + shape[axis + 1:]
                        )
                        return np.ascontiguousarray(
                            value.reshape(split_shape).swapaxes(axis, axis + 1).reshape(shape)
                        )

                    if name.endswith(".in_proj_qkv.weight"):
                        qk_size = 2 * config.linear_num_key_heads * config.linear_key_head_dim
                        value = np.concatenate((
                            value[:qk_size],
                            reorder(value[qk_size:], 0, head_v_dim),
                        ))
                    elif name.endswith((".in_proj_z.weight", ".in_proj_a.weight", ".in_proj_b.weight")):
                        head_dim = head_v_dim if name.endswith(".in_proj_z.weight") else 1
                        value = reorder(value, 0, head_dim)
                    elif name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")):
                        value = reorder(value, 0, 1)
                    elif name.endswith(".conv1d.weight"):
                        value = value.squeeze(1)
                        qk_size = 2 * config.linear_num_key_heads * config.linear_key_head_dim
                        value = np.concatenate((
                            value[:qk_size],
                            reorder(value[qk_size:], 0, head_v_dim),
                        ))
                    elif name.endswith(".out_proj.weight"):
                        value = reorder(value, 1, head_v_dim)

            gguf_name = tensor_map.get_name(
                source_name, try_suffixes=(".weight", ".bias"),
            )
            assert gguf_name is not None, source_name
            if name == "model.embed_tokens.weight":
                embedding_bytes = tensor.view(torch.uint8).numpy()
                writer.add_tensor(gguf_name, embedding_bytes,
                                  raw_dtype=gguf.GGMLQuantizationType.BF16)
                writer.add_tensor(
                    tensor_map.get_name("lm_head.weight", try_suffixes=(".weight",)),
                    embedding_bytes.copy(),
                    raw_dtype=gguf.GGMLQuantizationType.BF16,
                )
            else:
                writer.add_tensor(
                    gguf_name, np.ascontiguousarray(value, dtype=np.float16),
                    raw_dtype=gguf.GGMLQuantizationType.F16,
                )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    reader = gguf.GGUFReader(str(path))
    for tensor in reader.tensors:
        if tensor.name in encoded_experts:
            np.testing.assert_array_equal(tensor.data, encoded_experts[tensor.name])

    model = _make_model(config, expert_rank=1, expert_size=2)
    load_model(model, str(path))
    experts = model.model.layers[0].mlp.experts
    assert experts.local_expert_ids == (2, 3)

    loaded = dict(model.named_parameters())
    gate_up_name = "model.layers.0.mlp.experts.gate_up_proj"
    source_gate = torch.from_numpy(
        quantized_experts[(gate_up_name, "gate_proj")]
    )[list(experts.local_expert_ids)]
    source_up = torch.from_numpy(
        quantized_experts[(gate_up_name, "up_proj")]
    )[list(experts.local_expert_ids)]
    expected_gate_up = torch.cat((source_gate, source_up), dim=1).to(torch.bfloat16)
    torch.testing.assert_close(loaded["model.layers.0.mlp.experts.gate_up_proj"], expected_gate_up)

    down_name = "model.layers.0.mlp.experts.down_proj"
    source_down = torch.from_numpy(
        quantized_experts[(down_name, "down_proj")]
    )[list(experts.local_expert_ids)]
    torch.testing.assert_close(
        loaded["model.layers.0.mlp.experts.down_proj"], source_down.to(torch.bfloat16),
    )
    torch.testing.assert_close(
        loaded["model.layers.0.mlp.shared_expert.gate_up_proj.weight"],
        expected["model.layers.0.mlp.shared_expert.gate_up_proj.weight"],
    )
    for name, tensor in expected.items():
        if name.endswith((
            ".experts.gate_up_proj",
            ".experts.down_proj",
            ".shared_expert.gate_up_proj.weight",
        )):
            continue
        torch.testing.assert_close(
            loaded[name], expected_f16.get(name, tensor).to(loaded[name].dtype),
            rtol=0, atol=0, msg=name,
        )
