# Grouped MM + GeLU + MXFP8 优化方案

一个内核依次完成多专家 MXFP8 矩阵乘、`gelu_tanh` 激活与动态量化，累加结果直接交给 Vector 量化写出，省掉中间激活张量的全局内存读写。

[接口与示例](README.md) · [实测结果](#实测结果) · [精度验证](#精度验证)

## 计算与瓶颈

两组实测输入为等长双专家的 `4096×3584 · N=3584 · E=2` 和 `4096×7168 · N=4608 · E=2`，对照 CANN 原生接口 `cann_ops_transformer.grouped_matmul_activation_quant`（见[对照实现](../../../src/xpu_kernels/_profile_baselines.py)）。两端使用相同的 MXFP8 输入、非转置 NZ 权重、E8M0 共享指数、累计行尾 `group_list_type=0` 和 `scale_alg=0`。

核内同时约束多级片上缓冲。AIC 侧需在 512 KiB L1（双缓冲）、64 KiB L0A/L0B 和 256 KiB L0C 内排布矩阵块与 E8M0 缩放指数。AIV 侧尾处理要在统一缓冲区（UB）内完成 FP32 激活与 MXFP8 量化。分块过大可能放不下尾处理双缓冲，分块过小则会增加总块数。

## 优化方案

主机端 [grouped_matmul_activation_quant.cpp](../../../csrc/ascend/grouped_matmul_activation_quant.cpp) 按以下顺序确定分块。先在 `{256, 128, 64}` 中选取 `baseN` 与 16 对齐的 `baseM`（上限 128），使估算总块数尽量饱和可用 AIC 核数，再按每 AIV 尾处理元素上限裁剪 `baseM`。

当尾处理双缓冲需求 `CalcEpilogueUbBytes(baseM, baseN, 2, kernelTaskRatio)` 超出 `ubSize` 时，调度以 16 行为步长向下搜索可放进双缓冲的最大 `candidate`。只有满足 `CeilDiv(avgGroupM, candidate) <= CeilDiv(avgGroupM, baseM)`、即每组 M 方向块数不增加时，才把 `baseM` 缩小到该候选值，否则保持原 `baseM` 退回单缓冲。

随后依次在 `{256, 128, 64}` 中挑出能放进双缓冲 L0A 和 L0B 的最大 `baseK`，按 256 KiB L0C 决定累加器双缓冲，再在 512 KiB 双缓冲 L1 内向上倍增 `stepK` 确定 `kAL1`、`kBL1` 及对应缩放块宽。

[设备内核](../../../kernels/include/xpu_kernels/grouped_matmul_activation_quant/kernel.hpp) 实例化 `GemmUniversal`，由 `BlockSchedulerGmmSwatWithTailSplit` 调度跨专家块与尾块，`BlockMmad` 在 Cube 侧完成带 E8M0 缩放的 MXFP8 矩阵乘，`BlockEpilogueGeluTanhMxQuant` 在 Vector 侧处理矩阵乘结果并写出 `y` 与 `y_scale`。

当前实现仅开放非转置 NZ 权重和 `scale_alg=0` 这一条路径，权重须在调用前预打包为 NZ 格式。

## 实测结果

在 Ascend 950DT 的两组 MXFP8 等长专家输入上，`4096×3584 · N=3584 · E=2` 中 CANN 为 146.04 μs，XPU 为 140.49 μs（加速 1.04×）。在 `4096×7168 · N=4608 · E=2` 上，CANN 为 338.96 μs，XPU 为 371.05 μs（0.91×），慢于 CANN 原生，多用 32.09 μs。

<!-- BEGIN kernel-matrix -->
### Ascend 950DT · MXFP8

对照 CANN 的 `cann_ops_transformer.grouped_matmul_activation_quant`，两端使用相同 MXFP8 输入、非转置 NZ 权重和 E8M0 指数，包含 GeLU 与 MXFP8 输出量化。权重预打包在测量前完成。两组均为两个等长专家。

| 输入规模 | CANN (μs) | XPU (μs) | 加速比 |
| :--- | ---: | ---: | ---: |
| 4096×3584 · N=3584 · E=2 | 146.04 | 140.49 | 1.04× |
| 4096×7168 · N=4608 · E=2 | 338.96 | 371.05 | 0.91× |

校验输出后预热 20 次。表中耗时为 msprof 记录的后续 20 次调用的内核耗时中位数。

[早期对照数据](../../../results/benchmarks/grouped_matmul_activation_quant-paired.jsonl)

[逐次样本与精度](../../../results/benchmarks/grouped_matmul_activation_quant-model.jsonl) · [复现方法](../../benchmarking.md#cann-分组矩阵乘激活量化)
<!-- END kernel-matrix -->

## 精度验证

[独立参考](../../../src/xpu_kernels/grouped_matmul_activation_quant_golden.py) 将 NZ 权重还原为稠密矩阵，展开输入与权重的 E8M0 指数并在 FP64 下逐专家计算，在量化前舍入到 BF16。固定用例覆盖双专家、分组边界和零块，首组历史记录见 [grouped_matmul_activation_quant-npu.jsonl](../../../results/benchmarks/grouped_matmul_activation_quant-npu.jsonl)。

| 输出 | 参考类型 | 最大绝对误差 |
| :--- | :--- | ---: |
| `y` | float8_e4m3fn | 0 |
| `y_scale` | uint8 | 逐字节一致 |

补充精度检查采用非均匀分组（两专家分别处理 96 行和 160 行），改变权重输出列及缩放指数。浮点输出逐元素检查 `abs(y - ref) <= 0.02 + 0.05 * abs(ref)`，相对误差排除参考值为零的元素，量化指数逐字节一致。

| 输入 | 输出 | 最大绝对误差 | 最大相对误差 |
| :--- | :--- | ---: | ---: |
| 非均匀分组 | `y` | 0 | 0 |
| 非均匀分组 | `y_scale` | 0 | 逐字节一致 |
