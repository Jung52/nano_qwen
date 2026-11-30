# EP 与 Qwen3.5 MoE GGUF 适配

本文记录 EP 并行拓扑、专家参数分片、Qwen3.5 MoE GGUF 加载与 routed-expert 执行基线。

## 当前接口

- `Config.expert_parallel_size` 声明 EP 规模。
- `Config.world_size` 返回 `tensor_parallel_size * expert_parallel_size`。
- 当前仍限定 `tensor_parallel_size=1`，所以首版目标是 EP-only。
- EP 大于 1 时，当前实现要求 Qwen3.5 MoE、BF16、eager、同步调度。CUDA Graph、async scheduling、FP8 和 TP+EP 留到后续验收。
- `ModelRunner` 和 `LLMEngine` 按 `Config.world_size` 创建进程组和 worker。

## Rank 排布

全局 rank 使用如下布局：

```text
global_rank = expert_rank * tensor_parallel_size + tensor_rank
```

EP-only、EP=2 时，rank 0 和 rank 1 属于同一个 expert-parallel group。每个 rank 的 tensor-parallel size 仍为 1，因此 attention、GDN、embedding 和 LM head 不会因为 EP 被错误切半。

TP 与 EP 同时大于 1 时，`parallel_state.py` 会创建两组正交的 process group，但当前配置仍拒绝 TP 大于 1。这个布局先固定下来，后续再开放 TP+EP。

## 已改动位置

- [parallel_state.py](../src/nano_qwen/utils/parallel_state.py) 负责 group 创建、rank 查询和 TP/EP collective 包装。
- [config.py](../src/nano_qwen/config/config.py) 增加 EP 配置、world size 和首版运行限制。
- [llm_engine.py](../src/nano_qwen/engine/llm_engine.py) 按总 world size 启动 worker。
- [model_runner.py](../src/nano_qwen/engine/model_runner.py) 初始化 process group，并使用 TP size 计算 KV head 分片。
- [linear.py](../src/nano_qwen/layers/linear.py)、[embed_head.py](../src/nano_qwen/layers/embed_head.py) 和 [qwen3_5.py](../src/nano_qwen/models/qwen3_5.py) 改用 TP group，而不是把默认 world group 当成 TP group。
- [engine_ops.py](../src/nano_qwen/cache/engine_ops.py) 禁止 PD 原型与 EP 混用。

## 专家参数分片与加载

- `Qwen3_5RoutedExperts` 根据 EP rank 只分配连续的本地专家参数。例如 EP=2 时，rank 0 持有前半部分专家，rank 1 持有后半部分专家。EP=1 的参数形状保持完整。
- BF16 MoE loader 仍为 checkpoint 中的全部全局专家构造 schema，并检查缺失项、重复键、shape 和 dtype。通过校验后只把本 rank 持有的专家权重拷贝到本地参数。
- GGUF loader 映射 Qwen3.5 MoE 张量名，把 BF16/F16 普通权重载入运行时 BF16 参数，并逐个专家解码 MXFP4 权重，只在当前 rank 上展开本地专家。
- routed experts 的全局编号保留在 router 输出中，loader 根据 rank 的连续专家区间填充本地参数槽。

## Routed expert 执行

- 每个 EP rank 接收相同的隐藏状态和路由结果，只保留属于本 rank 的路由权重，计算本地专家的部分输出。
- EP 组对 routed-expert 部分输出执行 all-reduce sum，使每个 rank 得到与全局路由加权和一致的结果。
- 这是易于对照的正确性基线。它没有使用 all-to-all token dispatch，因此所有 rank 都运行 router 与共同的非专家层。
- EP 大于 1 时目前要求 Qwen3.5 MoE、eager、同步调度。CUDA Graph、异步调度、TP+EP、FP8 MoE 和 PD 原型组合均未开放。

## GGUF 使用

目标模型仓库提供 BF16 与 F16 两个主 GGUF 变体。当前 loader 面向文本 GGUF 文件，不消费单独的 `mmproj` 视觉文件。若模型文件和配置不在同一目录，默认从 `unsloth/Qwen3.5-35B-A3B` 读取 Transformers 配置与 tokenizer，也可分别用 `--config-model` 和 `--tokenizer` 覆盖。

EP=8 的文本推理命令示例：

```bash
HF_ENDPOINT=https://hf-mirror.com PYTHONPATH=src python -m nano_qwen \
  --model /models/path/to/model.gguf \
  --expert-parallel-size 8 --eager --no-async-scheduling \
  --max-model-len 4096 --max-num-batched-tokens 1024 \
  --prompt "用一句话介绍 Qwen3.5。"
```

## 验收状态

[test_parallel_state.py](../tests/test_parallel_state.py) 覆盖 EP 配置限制和 EP-only group mapping。[test_moe_checkpoint_loader.py](../tests/test_moe_checkpoint_loader.py) 覆盖 safetensors EP=2 分片、全局专家校验、routed-output 合并，以及合成 GGUF 的 MXFP4 解码和 GDN 权重布局还原。

本地合成 GGUF 与 CPU/control-plane 单元测试通过。目标完整权重没有下载，真实权重加载、真实多卡 EP 输出一致性和性能仍需在租用 GPU 环境验证。
