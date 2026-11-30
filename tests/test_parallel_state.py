from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from nano_qwen.config import Config
from nano_qwen.utils import parallel_state


def moe_config(**overrides):
    values = dict(
        model_type="qwen3_5_moe_text",
        dtype=torch.bfloat16,
        max_position_embeddings=4096,
        hidden_act="silu",
        num_experts=32,
        num_experts_per_tok=12,
        moe_intermediate_size=192,
        shared_expert_intermediate_size=32,
        layer_types=["full_attention"],
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_ep_config_declares_world_size_and_requires_eager(tmp_path):
    with patch(
        "nano_qwen.config.config.AutoConfig.from_pretrained",
        return_value=moe_config(),
    ):
        config = Config(str(tmp_path), expert_parallel_size=2, enforce_eager=True)
        assert config.tensor_parallel_size == 1
        assert config.expert_parallel_size == 2
        assert config.world_size == 2

        with pytest.raises(ValueError, match="enforce_eager"):
            Config(str(tmp_path), expert_parallel_size=2)


def test_ep_config_rejects_dense_and_non_divisible_models(tmp_path):
    with patch(
        "nano_qwen.config.config.AutoConfig.from_pretrained",
        return_value=moe_config(model_type="qwen3_5_text"),
    ):
        with pytest.raises(ValueError, match="MoE model"):
            Config(str(tmp_path), expert_parallel_size=2, enforce_eager=True)

    with patch(
        "nano_qwen.config.config.AutoConfig.from_pretrained",
        return_value=moe_config(num_experts=31),
    ):
        with pytest.raises(ValueError, match="divisible"):
            Config(str(tmp_path), expert_parallel_size=2, enforce_eager=True)


def test_ep_process_group_layout_for_ep_only():
    parallel_state.clear_parallel_groups()
    created = []

    def new_group(ranks):
        group = tuple(ranks)
        created.append(group)
        return group

    with patch.object(dist, "is_initialized", return_value=True), \
            patch.object(dist, "get_world_size", return_value=2), \
            patch.object(dist, "get_rank", return_value=1), \
            patch.object(dist, "new_group", side_effect=new_group):
        parallel_state.initialize_parallel_groups(1, 2)
        assert parallel_state.get_tensor_parallel_rank() == 0
        assert parallel_state.get_tensor_parallel_size() == 1
        assert parallel_state.get_expert_parallel_rank() == 1
        assert parallel_state.get_expert_parallel_size() == 2
        assert parallel_state.get_expert_parallel_global_ranks() == (0, 1)
        assert created == [(0, 1)]

    parallel_state.clear_parallel_groups()


def test_gguf_uses_public_qwen35_config_source_when_standalone(tmp_path):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"synthetic")
    config = moe_config()

    with patch(
        "nano_qwen.config.config.AutoConfig.from_pretrained",
        return_value=config,
    ) as from_pretrained:
        runtime = Config(str(model_path))

    assert runtime.is_gguf
    assert runtime.model_dir == str(tmp_path)
    assert runtime.config_model == "unsloth/Qwen3.5-35B-A3B"
    assert runtime.hf_config.dtype == torch.bfloat16
    from_pretrained.assert_called_once_with("unsloth/Qwen3.5-35B-A3B")
