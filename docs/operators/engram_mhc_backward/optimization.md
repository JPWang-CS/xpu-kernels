# Engram mHC 反向的优化设计

<!-- BEGIN kernel-matrix -->
## Ascend 950DT · BF16

PyTorch 直接使用前向缓存，按链式法则计算各输入梯度，不计前向重算。未启用可选的 4H 归一化。

| 输入规模 | PyTorch (μs) | XPU (μs) | 加速比 |
| :--- | ---: | ---: | ---: |
| 1024×4×3584 · K=3840 | 2965.11 | 653.44 | 4.54× |

固定输入通过参考值校验后预热 20 次，取后续 20 次设备内核耗时的中位数。

[小尺寸回归数据](../../../results/benchmarks/engram_mhc_backward-paired.jsonl)

[逐次样本与精度](../../../results/benchmarks/engram_mhc_backward-model.jsonl) · [复现方法](../../benchmarking.md#模型尺寸)
<!-- END kernel-matrix -->

## 复用训练缓存

先对门控增量的 RMSNorm 求导，再计算投影、门控和两路归一化梯度。将残差旁路的上游梯度加回，按需执行 4H RMSNorm 反向，最后计算 mHC Post 的四项梯度。共享 Value 的梯度需要汇总四路贡献。

[设备内核](../../../kernels/include/xpu_kernels/engram_mhc_backward/kernel.hpp) · [DeepJIT 调度](../../../csrc/ascend/engram_mhc_backward.cpp) · [独立参考](../../../src/xpu_kernels/engram_mhc_backward_golden.py)

## 验证范围

使用 `T=H=K=256` 的 BF16 输入和对应缓存。CPU 参考重新计算 FP64 前向并用自动微分求导，另以中心差分核对残差梯度。

## 补充精度记录

[首组输入的历史记录](../../../results/benchmarks/engram_mhc_backward-npu.jsonl)

| 输出 | 参考类型 | 最大绝对误差 |
| :--- | :--- | ---: |
| `grad_x` | float64 | 1.45717e-16 |
| `grad_h_out` | float64 | 0 |
| `grad_h_post` | float64 | 3.73035e-14 |
| `grad_h_res` | float64 | 3.39728e-14 |
| `grad_memory` | float64 | 1.43673e-07 |
| `grad_key_weights` | float64 | 3.73022e-14 |
| `grad_value_weights` | float64 | 1.43674e-07 |
| `grad_key_gamma` | float64 | 1.34768e-09 |
| `grad_query_gamma` | float64 | 1.34768e-09 |
| `grad_post_gamma` | float64 | 7.18352e-08 |
| `grad_block_post_gamma` | float64 | 空张量 |

表中误差对应首组固定输入。当前没有相同条件下的原生基线。

### 补充精度检查

改变残差、混合系数和上游梯度，使用重新生成的缓存。未传入 block_post_gamma，对应的空梯度只核对形状。

浮点输出逐元素检查 `abs(y - ref) <= 0.02 + 0.05 * abs(ref)`。两列最大值可能来自不同元素。相对误差统计排除参考值为零的元素。

| 输入 | 输出 | 最大绝对误差 | 最大相对误差 |
| :--- | :--- | ---: | ---: |
| 非均匀输入与梯度 | `grad_x` | 3.75209e-09 | 0.0278868 |
| 非均匀输入与梯度 | `grad_h_out` | 3.05171e-05 | 0.00388973 |
| 非均匀输入与梯度 | `grad_h_post` | 4.01808e-08 | 7.75303e-08 |
| 非均匀输入与梯度 | `grad_h_res` | 6.58007e-08 | 1.31006e-07 |
| 非均匀输入与梯度 | `grad_memory` | 0.000297385 | 143.77 |
| 非均匀输入与梯度 | `grad_key_weights` | 8.88782e-10 | 1 |
| 非均匀输入与梯度 | `grad_value_weights` | 0.000397146 | 2.30182 |
| 非均匀输入与梯度 | `grad_key_gamma` | 1.8549e-07 | 9.56084 |
| 非均匀输入与梯度 | `grad_query_gamma` | 1.8549e-07 | 9.56084 |
| 非均匀输入与梯度 | `grad_post_gamma` | 1.15228e-07 | 5.75814e-08 |
| 非均匀输入与梯度 | `grad_block_post_gamma` | 空张量 | 空张量 |
