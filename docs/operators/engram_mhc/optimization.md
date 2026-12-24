# Engram mHC 优化方案

四路残差共享同一份 `value` 投影，常驻内核按行数选择分块方式，依次完成投影、归一化与门控，省去四路中间激活反复写回全局内存。

[接口与示例](README.md) · [实测结果](#实测结果) · [精度验证](#精度验证)

## 计算与瓶颈

前向先算 `mixed = h_res^T @ residual_in + h_post * h_out`（传入 `block_post_gamma` 时再做 4H 归一化）。

内核把 `memory` 投影为四路 Key 和一份共享 Value，对 Key 与 Query 分别做 RMSNorm（`epsilon=1e-6`）后求点积，再除以 `sqrt(H)` 得到 `score`。

门控系数为 `sigmoid(sign(score) * sqrt(max(abs(score), 1e-6)))`。四路各自用门控系数缩放共享的 Value，沿 H 维做 RMSNorm 后加回残差。

基准见[对照实现](../../../src/xpu_kernels/_profile_baselines.py)，msprof 记录为 40 个设备任务。在 `4096×4×3584` 下，单份四路 BF16 激活占 112 MiB，分步执行会反复从全局内存（GM）读写 `hidden`、`key`、归一化结果和门控增量。

## 优化方案

主机端 [engram_mhc.cpp](../../../csrc/ascend/engram_mhc.cpp) 面向两组固定几何（`H=3584, K=3840` 和 `H=7168, K=6144`，行数 256 对齐且在 1024 至 8192 之间）。`H=7168` 的 BF16 输入走 `kDynamicWave`。对于 `H=3584` 的 BF16 输入，`SelectRoute` 比较 `flat` 与 `grouped` 两个调度估算值。

针对实测的三组 BF16 `H=3584, K=3840` 输入（`groups = rows / 256`），路由结果如下表。

| 行数 `rows` | 分组参数 | 估算值对比 | 选中路径 |
|---:|---|---|---|
| 1024 | `groups=4`, `tile=128`, `owners=4` | `flat 394.75 < grouped 405.62` | `kBf16Panels` |
| 2048 | `groups=8`, `tile=256`, `owners=4` | `grouped 596.74 <= flat 729.34` | `kDynamicPanel` |
| 4096 | `groups=16`, `tile=256`, `owners=2` | `grouped 981.19 <= flat 1398.50` | `kDynamicPanel` |

在 `1024` 行的 `kBf16Panels` 路径下，[设备内核](../../../kernels/include/xpu_kernels/engram_mhc/kernel.hpp) 启 32 个 AIC 运行 `FourRegionCube`，直接计算 BF16 Key 和共享 Value 写入工作区 `keyCache` 与 `sharedValue`，再由 AIV 运行 `ResidualVector` 完成混合、归一化和门控写回。

在 `2048` 行和 `4096` 行的 `kDynamicPanel` 路径下，主机侧按团队宽度启动 `ActiveAicCount` 个 AIC（两组均为 32 个），工作区额外分配 `quantMemory`（`rows × K` 字节）、`quantWeights`（`4 × K × H` 字节）、统计区 `stats` 和同步区 `epochAck`。AIV 的 `DynamicPanel::UpdateResidual` 参与动态量化和残差更新，AIC 的 `DynamicPanel::ComputeProjections` 基于量化后的缓冲与权重完成投影并输出 `sharedValue`，两者通过控制信号衔接。

## 实测结果

在 Ascend 950DT 的三组 BF16 输入上，融合内核将设备任务数由 40 降至 1。`1024×4×3584 · K=3840`（`kBf16Panels`）由 1073.84 μs 降至 406.95 μs（2.64×），`2048×4×3584 · K=3840`（`kDynamicPanel`）由 2397.26 μs 降至 847.95 μs（2.83×），`4096×4×3584 · K=3840`（`kDynamicPanel`）由 4823.06 μs 降至 1515.00 μs（3.18×）。

<!-- BEGIN kernel-matrix -->
### Ascend 950DT · BF16

PyTorch 组合残差混合、Key 和 Value 投影、归一化与门控。两边均只返回 BF16 残差，未启用可选的 4H 归一化。

| 输入规模 | 单算子拼接 (μs) | XPU (μs) | 加速比 |
| :--- | ---: | ---: | ---: |
| 1024×4×3584 · K=3840 | 1073.84 | 406.95 | 2.64× |
| 2048×4×3584 · K=3840 | 2397.26 | 847.95 | 2.83× |
| 4096×4×3584 · K=3840 | 4823.06 | 1515.00 | 3.18× |

校验输出后预热 20 次。表中耗时为 msprof 记录的后续 20 次调用的内核耗时中位数。

[逐次样本与精度](../../../results/benchmarks/engram_mhc-paired.jsonl) · [复现方法](../../benchmarking.md#同卡配对测量)
<!-- END kernel-matrix -->

## 精度验证

[独立参考](../../../src/xpu_kernels/engram_mhc_golden.py) 在 FP64 下执行完整前向链路。首组固定用例用 1024 个相同 token 和仅第一列非零的 `memory`，使参考可缩减到单行单列，历史记录见 [engram_mhc-npu.jsonl](../../../results/benchmarks/engram_mhc-npu.jsonl)。当前未验证 FP8 精度。

| 输出 | 参考类型 | 最大绝对误差 |
| :--- | :--- | ---: |
| `y` | float64 | 5.00436e-07 |

补充精度检查改变每个 token 的残差、混合系数与记忆输入（保持单个有效记忆列，仅测 BF16），逐元素检查 `abs(y - ref) <= 0.02 + 0.05 * abs(ref)`，两列最大值可能来自不同元素，相对误差排除参考值为零的元素。

| 输入 | 输出 | 最大绝对误差 | 最大相对误差 |
| :--- | :--- | ---: | ---: |
| 非均匀输入 | `y` | 0.01172 | 0.00582463 |
