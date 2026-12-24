# Engram mHC 前向的优化设计

## 四路共享 Value

先计算 `mixed = h_res.mT @ residual_in + h_post[..., None] * h_out[..., None, :]`。传入 `block_post_gamma` 时沿 4H 归一化。四路分别投影 Key，共享一份 Value。归一化后的 Key 与 Query 做内积并除以 `sqrt(H)`，再经过带符号平方根与 sigmoid 得到门值。用门值缩放 Value，沿 H 归一化后加回残差。RMSNorm 使用 `epsilon=1e-6`。

[设备内核](../../../kernels/include/xpu_kernels/engram_mhc/kernel.hpp) · [DeepJIT 调度](../../../csrc/ascend/engram_mhc.cpp) · [独立参考](../../../src/xpu_kernels/engram_mhc_golden.py)

## 验证范围

使用 1024 个相同 token 和只有第一列非零的 memory，FP64 参考可缩减到一行、一个有效列。此例不覆盖 FP8 精度。

## Ascend 950DT 实测

首个输入为 `1024×4×3584`，数据类型为 BF16。预热 20 次，随后用 NPU Event 计时 10 批，每批 50 次。单次耗时中位数为 **406.253 μs**，批均值范围为 405.685–406.512 μs。首次编译不计入耗时。

[逐批样本与测试环境](../../../results/benchmarks/engram_mhc-npu.jsonl) · [测量方法](../../benchmarking.md)

| 输出 | 参考类型 | 最大绝对误差 |
| :--- | :--- | ---: |
| `y` | float64 | 5.00436e-07 |

表中误差对应计时使用的固定输入。当前没有相同条件下的原生基线。

### 补充精度检查

改变每个 token 的残差、混合系数和记忆输入，保持一个有效记忆列。此次只测 BF16。

浮点输出逐元素检查 `abs(y - ref) <= 0.02 + 0.05 * abs(ref)`。两列最大值可能来自不同元素。相对误差统计排除参考值为零的元素。

| 输入 | 输出 | 最大绝对误差 | 最大相对误差 |
| :--- | :--- | ---: | ---: |
| 非均匀输入 | `y` | 0.01172 | 0.00582463 |
