# Engram mHC 前向

```python
from xpu_kernels import engram_mhc

engram_mhc(residual_in, h_out, h_post, h_res, memory, key_weights, value_weights, key_gamma, query_gamma, post_gamma, block_post_gamma=None)
```

四路残差 `residual_in` 为 BF16 `[T,4,H]`，前缀也可以是 `[B,S]`，此时 `T=B×S`。`h_out` 为 BF16 `[T,H]`，`h_post` 和 `h_res` 为 FP32 `[T,4]` 和 `[T,4,4]`。`memory`、`key_weights`、`value_weights` 形状依次为 `[T,K]`、`[4,K,H]`、`[K,H]`，三者同时使用 BF16 或 FP8 E4M3FN。`key_gamma`、`query_gamma` 均为 BF16 `[4,H]`。可选 `block_post_gamma` 为 FP32 `[4H]`。

支持 `(H,K)=(3584,3840)` 或 `(7168,6144)`，`post_gamma` 为 `[H]`，分别使用 FP32 或 BF16。T 在 1024 到 8192 之间，按 256 对齐。7168 宽的 FP8 路径按 1024 对齐。仅返回更新后的 BF16 残差，不生成反向缓存。

在 Ascend 950 上配置 [DeepJIT 环境](../../getting-started.md#training)，再运行设备检查。

```bash
python -m xpu_kernels.cli test --device npu --operator engram_mhc
python -m xpu_kernels.cli bench --device npu --operator engram_mhc --warmup 20 --batches 10 --iterations-per-batch 50
```

[优化设计与验证范围](optimization.md)
