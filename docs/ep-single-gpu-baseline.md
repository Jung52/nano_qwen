# EP 第 1 步：单卡基线

本页固定 Expert Parallelism 正确性对照所用的模型、输入与执行条件。模型权重和完整验证结果保存在本地 `logs/ep-baseline/`。

## 模型与输入

- 模型为 `bayliner1980/Qwen3.5-2B-MoE-A1.3B`，revision `0ab0f2c0b07497038ac8f5dd15d133574413da28`。
- 权重 SHA-256 为 `dfe68d3bb33b7505a300fc753a536d51880b0e04d16b8c56d446030ff8c956c7`。2026-11-29 本地重新校验通过，含 2672 个 BF16 张量。
- 架构固定为 hidden size 2048、24 层、32 个 routed experts、top-12、expert intermediate size 192、shared expert intermediate size 32、tied embeddings。
- Tokenizer SHA-256 为 `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4`。
- 使用固定 token ID，不在对照运行时重新 tokenize。两组参考 prompt 为英文和中文，另有算术与中文问答用于 batch 对照。完整 ID 位于 `logs/ep-baseline/reference.json` 和 `logs/ep-baseline/validation.json`。
- 长 prefill 覆盖 63、64、65、255、256、257 tokens。分块预算固定为 64，记录的一次性与分块路径使用相同 prompt token IDs 和 teacher-forced decode token IDs。

## 后续 EP 正确性对照配置

EP=1 与 EP=2 使用相同 GPU 型号、checkpoint、输入 token、batch 和分块布局。首轮正确性对照固定为 BF16、TP=1、同步执行、eager 模式、`max_num_seqs=4`、`max_model_len=512`、`max_num_batched_tokens=257`、GPU memory utilization `0.72`、KV block size `256`、prefill chunk budget `64`。正确性通过后再单独比较 CUDA Graph 与性能。

参考验证脚本为 [validate_qwen35_moe_engine.py](../benchmarks/validate_qwen35_moe_engine.py)，Transformers token 和 logits 参考由 [export_qwen35_moe_reference.py](../benchmarks/export_qwen35_moe_reference.py) 固定。

## 已有单卡记录

2026-11-27 的验证报告来自 NVIDIA GeForce RTX 5070 Ti Laptop GPU，PyTorch `2.11.0+cu128`、CUDA `12.8`、Transformers `5.9.0`、Triton `3.6.0`、FlashAttention `2.8.3`。当次设置为 TP=1、`max_num_seqs=4`、`max_model_len=512`、`max_num_batched_tokens=257`、async scheduling 关闭、queue depth 1、piecewise prefill chunk budget 64、KV block size 256、GPU memory utilization `0.72`。Runner 的 eager 标志关闭，因此该记录还包含 Graph 路径。

- B1 对 Transformers 参考的两个固定 prompt 均为 9/9 logits argmax 匹配，greedy 输出匹配。
- B2 的两个请求均为 9/9 argmax 匹配，greedy 输出匹配。
- B4 共 35/36 logits argmax 匹配。中文问答为 8/9，其余请求匹配；四个 greedy 输出均与 B1 相同。
- Decode Graph 与 eager 对照通过，slot 复用对显式清零对照通过。
- 一次性与分块 prefill 的 GDN/KV state drift 超出诊断界限的长度为 65、255、257。255-token prompt 在第 4 个生成 token 分歧，一次性路径输出 token ID `74455`，64-token 分块路径输出 `846`。这属于既有基线现象，EP 变化不能把它归因成新回归。
- 63、64、256-token 的一次性与分块 greedy 输出一致且 state 检查通过。65、257-token greedy 输出一致，但 state drift 检查未通过。
- 混合 batch 对 B1 的 state drift 检查未通过。

## 验证范围与来源

完整报告、Transformers logits 和 checkpoint schema 的本地副本位于 `logs/ep-baseline/`。历史报告的验证脚本 SHA-256 与当前工作区一致。第 2 步已经修改并行拓扑相关源码，因此历史报告的源码哈希只代表 EP 接线前的基线快照，不再代表当前工作区。`logs/ep-baseline/manifest.json` 记录了当前哈希与历史哈希的差异。

当前 Windows Python 环境可见一张 RTX 5070 Ti Laptop GPU，但缺少 Triton 与 FlashAttention。WSL 的 `triton` Conda 环境提供 Python 3.10、PyTorch 2.11、Triton 和 pytest。本轮使用该环境运行了 loader 与并行拓扑相关单元测试，但没有针对当前 EP 源码重跑完整 engine 基线。因此现存报告仍代表第 2 步并行拓扑改动之前的历史代码快照。报告没有保存逐层 top-k expert ID，也没有记录 inference peak allocated/reserved memory。后续 EP 验收需额外逐层比较路由 ID，并在同一兼容运行环境下重跑 EP=1 eager 基线和 EP=2 eager 测试，同时记录每卡峰值显存。
