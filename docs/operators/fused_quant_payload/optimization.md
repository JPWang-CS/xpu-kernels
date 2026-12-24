# Quant Payload 优化方案

每个 Vector 核独自读入一行 `x`，在片上完成最大值统计、INT8 量化与 64 字节尾包拼装，分别写出 `payload` 与 `scale_out`，免去多轮临时张量读写。

[接口与示例](README.md) · [实测结果](#实测结果) · [精度验证](#精度验证)

## 计算与瓶颈

在 `16×2560` 的 BF16 输入上，[PyTorch 对照实现](../../../src/xpu_kernels/_profile_baselines.py)先按掩码清零并转 FP32，再求行最大绝对值、计算缩放因子和量化值，最后新建 `16×2624` 缓冲区，分四次切片写入特征、`scale`、专家编号和有效位。
每行 BF16 输入只有 5120 字节。分步计算时，FP32 特征、缩放因子和 INT8 量化结果都要写回全局内存（GM），再供后续任务读取。

![量化打包、固定槽位与加权合并的数据流](figures/dataflow.png)

图中 K1、K2、K3 对应 `fused_quant_payload`、`fused_send_slots`、`fused_owner_combine`。

## 优化方案

[设备内核](../../../kernels/include/xpu_kernels/fused_quant_payload/kernel.hpp) 启动 16 个 Vector 核，核号 `blockIdx` 直接对应行号 `row`，一核负责一整行 `2560` 个元素。主机侧校验与调度见 [csrc/ascend/fused_quant_payload.cpp](../../../csrc/ascend/fused_quant_payload.cpp)。

每核先把本行 BF16 特征（5120 字节）、8 个 INT32 专家编号（32 字节）和 1 字节有效位搬入统一缓冲区（Unified Buffer，UB）。Vector 单元求绝对值最大值后经 `V_S` 同步交给标量单元。标量函数 `ScalarCrDiv` 通过 Dekker 乘积误差估算除法余数，再连续两次用余数除以分母修正商，完成 `127 / xmSafe` 和 `sNum / d` 两次 FP32 除法，同时禁止乘加收缩。

```cpp
AscendC::Adds(workUb, workUb, 12582912.0f, h);
AscendC::Adds(workUb, workUb, -12582912.0f, h);
AscendC::Maxs(workUb, workUb, -128.0f, h);
AscendC::Mins(workUb, workUb, 127.0f, h);
```

Vector 单元缩放后用加减 `12582912.0f` 完成 FP32 最近偶数舍入，截断到 `[-128, 127]` 并经 FP16 转成 INT8 写出。非活动行（`active == 0`）把特征、专家编号和有效位全部清零，`scale` 写 `+0.0`。活动全零行（`active == 1` 且行最大值为 0）同样写出全零特征与 `+0.0` 的 `scale`，但保留原始 8 个专家编号并把有效位置 1。

| 字节偏移 | 长度 | 内容 |
|---|---:|---|
| `0..2559` | 2560 B | 量化后的 INT8 特征 |
| `2560..2563` | 4 B | FP32 `scale` 原始字节 |
| `2564..2595` | 32 B | 8 个 INT32 专家编号（非活动行写 0） |
| `2596` | 1 B | 有效标志（1 或 0） |
| `2597..2623` | 27 B | 零填充（对齐到 2624 B） |

## 实测结果

在 Ascend 950DT BF16 `16×2560` 输入上，单算子拼接（25 个设备任务）中位数为 53.19 μs，融合内核（1 个设备任务）为 3.70 μs，加速 14.39×。

<!-- BEGIN kernel-matrix -->
### Ascend 950DT · BF16

PyTorch 依次做掩码、逐行求最大值、缩放、舍入和字节打包。输出与 scale 均逐字节校验。

| 输入规模 | 单算子拼接 (μs) | XPU (μs) | 加速比 |
| :--- | ---: | ---: | ---: |
| 16×2560 | 53.19 | 3.70 | 14.39× |

校验输出后预热 20 次。表中耗时为 msprof 记录的后续 20 次调用的内核耗时中位数。

[逐次样本与精度](../../../results/benchmarks/fused_quant_payload-paired.jsonl) · [复现方法](../../benchmarking.md#同卡配对测量)
<!-- END kernel-matrix -->

## 精度验证

[独立参考](../../../src/xpu_kernels/fused_quant_payload_golden.py) 用 FP64 除法后转 FP32 核对布局与数值。固定输入 `16×2560` 下，融合输出的 `payload` 和 `scale_out` 与参考逐字节一致。

整网组合路径的历史设备区间与验证状态记录在 [Owner Combine 优化方案](../fused_owner_combine/optimization.md#实测结果) 中。
