# 分组计算与量化

<!-- BEGIN kernel-matrix -->
## Ascend 950DT · MXFP8

对照 CANN 的 `cann_ops_transformer.grouped_matmul_activation_quant`，两端使用相同 MXFP8 输入、非转置 NZ 权重和 E8M0 指数，包含 GeLU 与 MXFP8 输出量化。权重预打包在测量前完成。两组均为两个等长专家。

| 输入规模 | CANN (μs) | XPU (μs) | 加速比 |
| :--- | ---: | ---: | ---: |
| 4096×3584 · N=3584 · E=2 | 146.04 | 140.49 | 1.04× |
| 4096×7168 · N=4608 · E=2 | 338.96 | 371.05 | 0.91× |

固定输入通过参考值校验后预热 20 次，取后续 20 次设备内核耗时的中位数。

[旧版小尺寸回归数据](../../../results/benchmarks/grouped_matmul_activation_quant-paired.jsonl)

[逐次样本与精度](../../../results/benchmarks/grouped_matmul_activation_quant-model.jsonl) · [复现方法](../../benchmarking.md#cann-分组矩阵乘激活量化)
<!-- END kernel-matrix -->

[主机端](../../../csrc/ascend/grouped_matmul_activation_quant.cpp) 按 L1 和 UB 容量选择矩阵分块。[设备端](../../../kernels/include/xpu_kernels/grouped_matmul_activation_quant/kernel.hpp) 使用分组调度，Cube 计算 MXFP8 矩阵乘，Vector 执行 GeLU 和动态量化。仅提供非转置权重、scale_alg=0 这一条接口。

[独立参考](../../../src/xpu_kernels/grouped_matmul_activation_quant_golden.py) 将 NZ 还原为稠密矩阵，展开输入指数并用 FP64 逐专家计算，在量化前舍入到 BF16。固定用例覆盖两个专家、分组边界和零块。

## 补充精度记录

[首组输入的历史记录](../../../results/benchmarks/grouped_matmul_activation_quant-npu.jsonl)

| 输出 | 参考类型 | 最大绝对误差 |
| :--- | :--- | ---: |
| `y` | float8_e4m3fn | 0 |
| `y_scale` | uint8 | 逐字节一致 |

表中误差对应首组固定输入。当前没有相同条件下的原生基线。

### 补充精度检查

两个专家分别处理 96 行和 160 行。改变 NZ 权重的输出列、输入和权重的缩放指数。量化指数逐字节相同。

浮点输出逐元素检查 `abs(y - ref) <= 0.02 + 0.05 * abs(ref)`。两列最大值可能来自不同元素。相对误差统计排除参考值为零的元素。

| 输入 | 输出 | 最大绝对误差 | 最大相对误差 |
| :--- | :--- | ---: | ---: |
| 非均匀分组 | `y` | 0 | 0 |
| 非均匀分组 | `y_scale` | 0 | 逐字节一致 |
