# Owner Combine 优化方案

每个核负责一个 token，用片上的 FP32 累加器按槽位顺序汇总 8 路专家输出与权重的乘积，省去中间 gather 与乘积张量的显存往返。

[接口与示例](README.md) · [实测结果](#实测结果) · [精度验证](#精度验证)

## 计算与瓶颈

两张卡各负责 128 个专家。每个 token 选出 8 个专家，每个专家返回 2560 个 BF16 元素。

[PyTorch 对照实现](../../../src/xpu_kernels/_profile_baselines.py)先由 `topk_ids // 128` 算出归属卡，再用 `gather` 拼出 `16×8×2560` 的 BF16 张量，转 FP32 乘权重后沿 `top_k` 维求和，最后按掩码清零并转回 BF16。
中间的 `16×8×2560` 收集张量和 FP32 乘积张量都要写回全局内存（GM）再读出。

![量化打包、固定槽位与加权合并的数据流](../fused_quant_payload/figures/dataflow.png)

图中 K1、K2、K3 对应 `fused_quant_payload`、`fused_send_slots`、`fused_owner_combine`。

## 优化方案

[设备内核](../../../kernels/include/xpu_kernels/fused_owner_combine/kernel.hpp) 启动 16 个 Vector 核，核号 `t` 对应 token 索引。主机侧校验与调度见 [csrc/ascend/fused_owner_combine.cpp](../../../csrc/ascend/fused_owner_combine.cpp)。

每核先将本 token 的 8 个 `topk_ids`、8 个 FP32 `topk_weights` 和 1 字节 `active_mask` 搬入统一缓冲区（UB），并在 `calcBuf` 划分 3 段 FP32 缓冲（共 30720 字节）存放累加器 `accUb`、当前槽位 `vUb` 和乘积 `prodUb`。

`accUb` 清零后，核内按 `k = 0..7` 依次计算 `owner = (act ? ids[k] : 0) / 128`，直接从 GM 读入 `received_slots[owner, t, k, :]` 的 5120 字节并转为 FP32。

```cpp
AscendC::Muls(prodUb, vUb, w[k], h); // each product rounds to FP32
AscendC::Add(accUb, accUb, prodUb, h); // then add in slot order
```

每路先用 `Muls` 乘标量权重并独立舍入到 FP32，再用 `Add` 按槽位顺序 `k = 0..7` 累加，不合并为 FMA 也不改树形归约，用于匹配原 helper 的逐槽顺序舍入。8 路完成后，活动行经 `CAST_RINT` 转回 BF16 写出 5120 字节，非活动行直接填 0 写出。输入队列 `slotInQue` 当前为单缓冲，未做双缓冲预取。

## 实测结果

在 Ascend 950DT BF16 `2×16×8×2560` 输入上，单算子拼接（11 个设备任务）中位数为 32.59 μs，融合内核（1 个设备任务）为 3.54 μs，加速 9.21×。

<!-- BEGIN kernel-matrix -->
### Ascend 950DT · BF16

PyTorch 按专家编号确定来源，再使用 gather 取回槽位，按 FP32 权重做归约并转回 BF16。

| 输入规模 | 单算子拼接 (μs) | XPU (μs) | 加速比 |
| :--- | ---: | ---: | ---: |
| 2×16×8×2560 | 32.59 | 3.54 | 9.21× |

校验输出后预热 20 次。表中耗时为 msprof 记录的后续 20 次调用的内核耗时中位数。

[逐次样本与精度](../../../results/benchmarks/fused_owner_combine-paired.jsonl) · [复现方法](../../benchmarking.md#同卡配对测量)
<!-- END kernel-matrix -->

### 历史整网部署区间

原实验把固定容量集合通信、三个融合内核、独立专家并行（EP）通信组和图模式适配合并测量。以下为盘古 92B（INT8 专家权重、BF16 hidden）在双 Ascend 910B3（TP2/DP1/EP2、MTP3、并发 1、FULL_DECODE_ONLY）上的设备业务区间。正式窗口内原生与组合路径各采一次，取两卡较长区间，单位秒。

![MoE 原部署与组合路径的历史设备区间](../../assets/benchmark-moe.png)

图中展示 S3、S6、S8、S9 四组组合，灰色为原生路径，绿色为固定容量组合路径，数据来自历史官方 msprof `task_time` CSV 区间。完整 5 组记录见下表，原始文件见 [moe-fixed-capacity-historical.jsonl](../../../results/benchmarks/moe-fixed-capacity-historical.jsonl)。

| 输入 / 输出 token 数 | 原生路径（s） | 组合路径（s） |
|---|---:|---:|
| 188 / 1024 | 72.04 | 22.11 |
| 4096 / 1024 | 76.33 | 25.28 |
| 4096 / 2048 | 143.25 | 48.12 |
| 188 / 4096 | 272.88 | 91.25 |
| 15999 / 128 | 29.68 | 20.73 |

## 精度验证

[独立参考](../../../src/xpu_kernels/fused_owner_combine_golden.py) 默认按 `k = 0..7` 逐槽 FP32 舍入顺序计算，传入 `fp64=True` 时给出未转 BF16 的 FP64 数学结果。固定输入 `2×16×8×2560` 在 Ascend 950DT 上通过逐输出参考校验。

| 项目 | 状态 |
|---|---|
| 8192 / 2048 输出对照 | token 索引 16 出现差异，待排查 |
| DeepJIT 编译与单算子运行 | 950DT 固定输入通过 |
| 图模式 | 待验证 |
| 精度标准 2.1 与 GPU 双标杆 | 待验证 |
| CPU 参考测试、wheel 打包与资源检查 | 通过 |
