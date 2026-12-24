# 分组计算与量化

[主机端](../../../csrc/ascend/grouped_matmul_activation_quant.cpp) 按 L1 和 UB 容量选择矩阵分块。[设备端](../../../kernels/include/xpu_kernels/grouped_matmul_activation_quant/kernel.hpp) 使用分组调度，Cube 计算 MXFP8 矩阵乘，Vector 执行 GeLU 和动态量化。仅提供非转置权重、scale_alg=0 这一条接口。

[独立参考](../../../src/xpu_kernels/grouped_matmul_activation_quant_golden.py) 将 NZ 还原为稠密矩阵，展开输入指数并用 FP64 逐专家计算，在量化前舍入到 BF16。固定用例覆盖两个专家、分组边界和零块。

## Ascend 950DT 实测

首个输入为 `256×256`，数据类型为 MXFP8。预热 20 次，随后用 NPU Event 计时 10 批，每批 50 次。单次耗时中位数为 **68.026 μs**，批均值范围为 67.296–309.117 μs。首次编译不计入耗时。

[逐批样本与测试环境](../../../results/benchmarks/grouped_matmul_activation_quant-npu.jsonl) · [测量方法](../../benchmarking.md)

| 输出 | 参考类型 | 最大绝对误差 |
| :--- | :--- | ---: |
| `y` | float8_e4m3fn | 0 |
| `y_scale` | uint8 | 逐字节一致 |

表中误差对应计时使用的固定输入。当前没有相同条件下的原生基线。

### 补充精度检查

两个专家分别处理 96 行和 160 行。改变 NZ 权重的输出列、输入和权重的缩放指数。量化指数逐字节相同。

浮点输出逐元素检查 `abs(y - ref) <= 0.02 + 0.05 * abs(ref)`。两列最大值可能来自不同元素。相对误差统计排除参考值为零的元素。

| 输入 | 输出 | 最大绝对误差 | 最大相对误差 |
| :--- | :--- | ---: | ---: |
| 非均匀分组 | `y` | 0 | 0 |
| 非均匀分组 | `y_scale` | 0 | 逐字节一致 |
