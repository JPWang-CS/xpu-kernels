# Engram mHC Backward 优化方案

直接复用前向保存的 7 份训练缓存，在同一个常驻内核中完成链式求导与 64 路 `gamma` 归约。四路共享同一份 Value，反向时先汇总这四路梯度，再计算 Value 投影的权重梯度。

[接口与示例](README.md) · [实测结果](#实测结果) · [精度验证](#精度验证)

## 计算与瓶颈

反向直接读取前向缓存 `hidden`、`score`、`gate`、`key`、`value`、`mixed`、`delta`，不重算前向。PyTorch 基准见[对照实现](../../../src/xpu_kernels/_profile_baselines.py)。

链式求导依次经过增量 RMSNorm、四路共享 Value 梯度汇总、门控与带符号平方根导数、Key/Query RMSNorm、残差旁路 `dy` 加回、矩阵乘权重与记忆梯度以及 mHC Post 四项梯度。分步执行会把 `dd`、`dk`、`dh` 和多组 gamma 中间梯度反复写回全局内存（GM）再读出。

## 优化方案

主机端 [engram_mhc_backward.cpp](../../../csrc/ascend/engram_mhc_backward.cpp) 校验 18 个必选输入、1 个可选 `block_post_gamma` 和 11 个预分配输出，以 32 组 AIC 与 AIV（64 个 Vector 核）常驻启动，并一次分配整块连续工作区。未传入 `block_post_gamma` 时，第 11 个输出 `grad_block_post_gamma` 返回空张量。

[设备内核](../../../kernels/include/xpu_kernels/engram_mhc_backward/kernel.hpp) 把工作区依次划分为四段。`proj` 存 `2*T*H` 字节的 BF16 Value 投影梯度，`dhidden` 存 `4*T*H` 个 BF16 隐藏态梯度，`partial` 为 64 个 worker 各预留 14 行 FP32 gamma 部分和（4 行 key、4 行 query、1 行 post、4 行 block gamma 和 1 行 post-gamma 进位），`acc` 作为 Key 与临时累加区。

Vector 侧先完成增量 RMSNorm 求导、四路 Value 梯度汇总、门控和两路归一化求导，再把 `dy` 加回 `dhidden` 并按需执行 4H RMSNorm 反向。随后 Cube 与 Vector 协同完成 `grad_key_weights`、`grad_value_weights`、`grad_memory` 及 mHC Post 四项梯度。

调用方须保留并传入 7 份前向缓存，主机端需额外分配四段 GM 工作区，且隐藏宽度上限为 `7168`。

## 实测结果

在 Ascend 950DT BF16 `1024×4×3584 · K=3840` 输入上，PyTorch 单算子拼接（101 个设备任务）中位数为 2965.11 μs，融合内核（1 个设备任务）为 653.44 μs，加速 4.54×。

<!-- BEGIN kernel-matrix -->
### Ascend 950DT · BF16

PyTorch 直接使用前向缓存，按链式法则计算各输入梯度，不计前向重算。未启用可选的 4H 归一化。

| 输入规模 | 单算子拼接 (μs) | XPU (μs) | 加速比 |
| :--- | ---: | ---: | ---: |
| 1024×4×3584 · K=3840 | 2965.11 | 653.44 | 4.54× |

校验输出后预热 20 次。表中耗时为 msprof 记录的后续 20 次调用的内核耗时中位数。

[早期对照数据](../../../results/benchmarks/engram_mhc_backward-paired.jsonl)

[逐次样本与精度](../../../results/benchmarks/engram_mhc_backward-model.jsonl) · [复现方法](../../benchmarking.md#模型尺寸)
<!-- END kernel-matrix -->

## 精度验证

[独立参考](../../../src/xpu_kernels/engram_mhc_backward_golden.py) 在 CPU 上以 FP64 重算前向并用自动微分求导，另用中心差分核对残差梯度。首组用例采用 `T=H=K=256` 的 BF16 输入和缓存，历史记录见 [engram_mhc_backward-npu.jsonl](../../../results/benchmarks/engram_mhc_backward-npu.jsonl)。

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

补充精度检查改变残差、混合系数与上游梯度并使用重算缓存，未传 `block_post_gamma` 时空梯度只核对形状。浮点输出逐元素检查 `abs(y - ref) <= 0.02 + 0.05 * abs(ref)`，两列最大值可能来自不同元素，相对误差排除参考值为零的元素。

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
