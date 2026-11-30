from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoConfig

from nano_qwen.quantization import QuantizationConfig, get_quantization_config
from nano_qwen.quantization.checkpoint import read_quantization_metadata, read_hf_fp8_config


_DEFAULT_GGUF_CONFIG_MODEL = "unsloth/Qwen3.5-35B-A3B"


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    expert_parallel_size: int = 1
    enforce_eager: bool = False
    # Opt-in one-batch lookahead for steady decode. Prefill/admission still
    # use the original scheduler. Keep False for the reference baseline.
    async_scheduling: bool = False
    # GDN recurrent state is not part of the prefix-cache block payload.
    # Reject hybrid prefix reuse until matching state snapshots are cached.
    enable_prefix_cache: bool = False
    hf_config: AutoConfig | None = None
    full_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    is_hybrid: bool = False
    max_state_slots: int = 0
    quantization: str | None = None
    config_model: str | None = None
    tokenizer: str | None = None
    quant_config: QuantizationConfig | None = field(default=None, init=False)
    model_dir: str = field(default="", init=False)
    is_gguf: bool = field(default=False, init=False)

    def __post_init__(self):
        if self.async_scheduling and self.enable_prefix_cache:
            raise ValueError("async decode currently requires enable_prefix_cache=False")
        if self.tensor_parallel_size != 1:
            raise ValueError(
                "Only tensor_parallel_size=1 is supported until multi-GPU "
                "execution and state synchronization are validated"
            )
        if not 1 <= self.expert_parallel_size <= 8:
            raise ValueError("expert_parallel_size must be between 1 and 8")
        if self.tensor_parallel_size * self.expert_parallel_size > 8:
            raise ValueError("The total distributed world size cannot exceed 8")
        model_path = Path(self.model)
        self.is_gguf = model_path.suffix.lower() == ".gguf"
        if self.is_gguf:
            if not model_path.is_file():
                raise ValueError(f"GGUF model file does not exist: {self.model}")
            self.model_dir = str(model_path.parent)
            if self.quantization is not None:
                raise ValueError("GGUF weights cannot be combined with --quantization")
            metadata = None
            hf_quant = None
        else:
            if not model_path.is_dir():
                raise ValueError(f"Model directory does not exist: {self.model}")
            self.model_dir = str(model_path)
            metadata = read_quantization_metadata(self.model_dir)
            hf_quant = read_hf_fp8_config(self.model_dir) if metadata is None else None
        if metadata is not None and self.quantization is None:
            self.quantization = metadata["quant_method"]
        if hf_quant is not None and self.quantization is None:
            self.quantization = "fp8"
        config_source = self.config_model or self.model_dir
        if self.is_gguf and self.config_model is None and not (
            Path(self.model_dir) / "config.json"
        ).is_file():
            config_source = _DEFAULT_GGUF_CONFIG_MODEL
        self.config_model = config_source
        self.full_config = AutoConfig.from_pretrained(config_source)
        self.hf_config = getattr(self.full_config, "text_config", self.full_config)
        if self.is_gguf:
            self.hf_config.dtype = torch.bfloat16
        model_type = getattr(self.hf_config, "model_type", "qwen3_5_text")
        if model_type not in ("qwen3_5_text", "qwen3_5_moe_text"):
            raise ValueError(f"Unsupported text model type: {model_type!r}")
        if self.expert_parallel_size > 1:
            if model_type != "qwen3_5_moe_text":
                raise ValueError("expert_parallel_size > 1 requires a Qwen3.5 MoE model")
            if self.async_scheduling:
                raise ValueError("Expert parallel execution currently requires async_scheduling=False")
            if not self.enforce_eager:
                raise ValueError("Expert parallel execution currently requires enforce_eager=True")
        if model_type == "qwen3_5_moe_text":
            self._configure_moe()

        self.quant_config = get_quantization_config(self.quantization, hf_quant)
        if self.quant_config is not None:
            if self.tensor_parallel_size != 1:
                raise ValueError("FP8 currently requires tensor_parallel_size=1")
            if metadata is None and hf_quant is None:
                raise ValueError("FP8 requires a converted nano_qwen checkpoint or HF block FP8 config")
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8

        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)

        layer_types = getattr(self.hf_config, "layer_types", None)
        self.is_hybrid = isinstance(layer_types, list) and any(
            t != "full_attention" for t in layer_types
        )
        if self.is_hybrid and self.enable_prefix_cache:
            raise ValueError(
                "Hybrid prefix cache requires matching GDN conv/recurrent "
                "state snapshots; KV-only prefix reuse is unsupported"
            )

    def _configure_moe(self):
        config = self.hf_config
        if self.quantization is not None or config.dtype != torch.bfloat16:
            raise ValueError("Qwen3.5 MoE requires an unquantized BF16 checkpoint")
        if config.hidden_act != "silu":
            raise ValueError(f"Qwen3.5 MoE expects silu, got {config.hidden_act!r}")
        if not 1 <= config.num_experts_per_tok <= config.num_experts:
            raise ValueError("Qwen3.5 MoE requires 1 <= num_experts_per_tok <= num_experts")
        if config.moe_intermediate_size <= 0 or config.shared_expert_intermediate_size < 0:
            raise ValueError("MoE expert width must be positive and shared expert width nonnegative")
        if config.num_experts % self.expert_parallel_size:
            raise ValueError("num_experts must be divisible by expert_parallel_size")

    @property
    def world_size(self) -> int:
        return self.tensor_parallel_size * self.expert_parallel_size

