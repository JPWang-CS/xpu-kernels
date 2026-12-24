# Engram mHC 反向

```python
from xpu_kernels import engram_mhc_backward

engram_mhc_backward(x, h_out, h_post, h_res, memory, key_weights, value_weights, key_gamma, query_gamma, post_gamma, dy, hidden, score, gate, key, value, mixed, delta, block_post_gamma=None)
```

`x` 是[前向](../engram_mhc/README.md)中的 `residual_in`。反向要求 T、H、K 为 256 的正整数倍且 H 不超过 7168，`post_gamma` 可为 BF16 或 FP32。需要训练路径提供同一次计算的七个缓存。仅有普通前向的返回值无法调用反向。

`dy`、`hidden`、未归一化的 `key` 及 `delta` 均为 BF16 `[T,4,H]`，`score`、`gate` 为 FP32 `[T,4]`，`value` 为 BF16 `[T,H]`。`mixed` 与 `x` 同形，有 `block_post_gamma` 时为 FP32，否则为 BF16。支持 `[B,S]` 前缀。

依次返回前十个输入的梯度和 `block_post_gamma` 梯度。未启用 4H 归一化时最后一项为空张量。三个投影相关输入的梯度均为 BF16，其余梯度与对应输入类型相同。

需要 Ascend 950 和[匹配的 Omni 扩展](../../getting-started.md#omni-training)。运行设备检查：

```bash
python -m xpu_kernels.cli test --device npu --operator engram_mhc_backward
```

[优化设计与验证范围](optimization.md)
