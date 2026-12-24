# mHC Post Backward 优化方案

Cube 把 4 个 token 合批计算一个 `16×16` 结果块，仅四个 `4×4` 对角块为有效 `grad_h_res`。Vector 在同一循环算出其余三项梯度并打包 `grad_y`，避免重复读取 `grad_y`。

[接口与示例](README.md) · [实测结果](#实测结果) · [精度验证](#精度验证)

## 计算与瓶颈

算子接收 5 个输入，三维布局 `T×4×D`，四维布局 `B×S×4×D`（token 总数为 `B×S`）。

| 参数 | 说明 |
|---|---|
| `x` | 旧的 4 条残差流，每条长度为 `D` |
| `grad_y` | 混合输出收到的上游梯度 |
| `h_res` | `4×4` 混合系数，决定旧流如何组合成新流 |
| `h_out` | 长度为 `D` 的子层输出，例如 Attention 或 MoE 输出 |
| `h_post` | 4 个系数，决定子层输出按多大比例加回每条流 |

前向按 `h_res` 混合旧流再按 `h_post` 加回 `h_out`（`i`、`j` 为 0 到 3，`d` 为特征位置）。

$$
Y_{j,d}=\sum_i {\text{h\textunderscore res}}_{i,j}x_{i,d}+{\text{h\textunderscore post}}_{j} {\text{h\textunderscore out}}_{d}.
$$

反向计算四项梯度。

$$
\begin{aligned}
{\text{grad\textunderscore x}}_{i,d} &= \sum_j {\text{h\textunderscore res}}_{i,j}{\text{grad\textunderscore y}}_{j,d},\\
{\text{grad\textunderscore h\textunderscore res}}_{i,j} &= \sum_d x_{i,d}{\text{grad\textunderscore y}}_{j,d},\\
{\text{grad\textunderscore h\textunderscore out}}_{d} &= \sum_j {\text{h\textunderscore post}}_{j}{\text{grad\textunderscore y}}_{j,d},\\
{\text{grad\textunderscore h\textunderscore post}}_{j} &= \sum_d {\text{h\textunderscore out}}_{d}{\text{grad\textunderscore y}}_{j,d}.
\end{aligned}
$$

单 token 的 `grad_h_res` 仅 `4×4`，若单独占一个 `16×16` Cube 块，4 个 token 要生成 4 个大块且每块只取 16 个有效值。同时四个输出都依赖 `grad_y`，分开执行会导致重复从 GM 读取 `grad_y`。

![mHC Post Backward 数据流示意](figures/dataflow.png)

图中箭头表示数据依赖与跨核同步。

## 优化方案

### Cube 侧合批与 L1/L0 流水

AIC（Cube 矩阵计算核）只承担 `grad_h_res = x @ grad_y.T`。入口 [kernel.hpp](../../../kernels/include/xpu_kernels/mhc_post_backward/kernel.hpp) 设 `n=4`、`group=4`，把 4 个 token 的 `x` 和 `grad_y` 沿行拼成 `16×D`，一次 `Mmad` 算出 `16×16` 结果，四个对角 `4×4` 小块即为这 4 个 token 的 `grad_h_res`，非对角块不写出。按结果块计，补齐计算从 4 块降为 1 块。

下面摘自 `kernel.hpp` 的常量与实例化段（省略中间容量计算代码）。

```cpp
constexpr uint64_t n = 4;
constexpr uint64_t group = 4;
constexpr uint64_t batch_per_aiv = group / 2;
constexpr uint64_t ub = XPU_MHC_UB;
constexpr uint64_t width = XPU_MHC_D;
t.n = n;
t.tileD = tile;
t.cubeBatchGroup = group;
t.cubeL1K = tile;
t.cubeBaseK = base_k;
t.cubeKPartitionCount = 1;
t.cubeKPartitionSize = (width + tile - 1) / tile * tile;
AiInfraMhcPostBackward::AiInfraMhcPostBackwardKernelOptimized<XPU_MHC_TYPE, true, false, false> op;
op.Init(grad_y, x, h_res, h_out, h_post, grad_x, grad_h_res, grad_h_out, grad_h_post,
        nullptr, &t, &pipe);
op.Process();
```

`IS_HRES=true` 表示需计算 `grad_x`。[cube.hpp](../../../kernels/include/xpu_kernels/mhc_post_backward/cube.hpp) 中 `DataCopyA` 用 `Nd2NzParams` 将 `x` 转为 NZ 格式搬入 L1，`LoadDataA` 与 `LoadDataB` 送入 L0，`Mmad` 累加到 FP32 L0C，跨 K 块时仅首块置位 `initializeC`。

```cpp
__aicore__ inline void Compute(const LocalTensor<float>& l0cResult, const LocalTensor<T>& aL0,
    const LocalTensor<T>& bL0, uint32_t size, bool initializeC)
{
    MmadParams params{};
    params.m = 16;
    params.n = 16;
    params.k = size;
    params.disableGemv = true;
    params.cmatrixInitVal = initializeC;
    Mmad(l0cResult, aL0, bL0, params);
}
```

L1 中的 `x` 与打包后 `gradY` 以及 L0A、L0B、L0C 均配双缓冲，MTE1、M、FIX 由硬件 event 串联。主循环在计算当前 K 块时预取下一块 `x`（省略中间 cross-core 等待、L0 装载和 `Mmad` 调用）。

```cpp
for (uint32_t k = 0; k < cubeParams_.hiddenSize; k += cubeParams_.l1TileK, l1PingPongIndex ^= 1) {
    const uint32_t realK = Min(cubeParams_.l1TileK, cubeParams_.hiddenSize - k);
    WaitFlag<HardEvent::MTE2_MTE1>(eventIdMte2ToMte1_[l1PingPongIndex]);
    if (k + cubeParams_.l1TileK < cubeParams_.hiddenSize) {
        const uint32_t nextL1PingPongIndex = l1PingPongIndex ^ 1;
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdMte1ToMte2_[nextL1PingPongIndex]);
        DataCopyA(xGlobal[offset], k + cubeParams_.l1TileK, count, nextL1PingPongIndex);
        SetFlag<HardEvent::MTE2_MTE1>(eventIdMte2ToMte1_[nextL1PingPongIndex]);
    }
}
```

写回时 Fixpipe 复制范围包含当前小块前面的 `prefix` 列。源码按 token 和行号倒序写出，使后写出的有效行覆盖前一次写入的前缀重叠区。

```cpp
for (uint64_t batch = count; batch-- > 0;) {
    const uint64_t columnOffset = batch * cubeParams_.headCount;
    const uint64_t prefix = columnOffset % CUBE;
    fixpipeParams.nSize = prefix + cubeParams_.headCount;
    for (uint64_t row = cubeParams_.headCount; row-- > 0;) {
```

### Vector 侧三路梯度融合与 grad_y 打包

AIV（Vector 向量计算核）入口位于 [vector.hpp](../../../kernels/include/xpu_kernels/mhc_post_backward/vector.hpp)，沿 `D` 按 `tileD` 搬入 `gradY` 和 `hOut` 后调用 `ComputeVec<HEADS>`。

```cpp
ComputeVec<HEADS>(gradY[batch * HEADS * tilingData_->tileD],
    hOut[batch * tilingData_->tileD],
    hResBatch,
    hPostWeights[batch * Align(HEADS, FLOAT_BLOCK_ELEMENTS)],
    gradX[batch * HEADS * tilingData_->tileD], gradHOut[batch * tilingData_->tileD],
    accumulators[batch * HEADS * GRAD_H_POST_ACCUMULATOR_ELEMENTS], packedGradY, size);
```

融合函数 `ComputeVecVF` 对每个 64 元素块连续完成四件事。先载入 4 个 head 的 `grad_y` 到 FP32 寄存器并同步打包进 `packedGradY`，再乘 `h_post` 写出 `grad_h_out`，用 `h_out` 累加带补偿项的 `grad_h_post` 64 元素部分和，最后乘 `h_res` 写出 `grad_x`（省略签名与前置加载）。

```cpp
Reg::Mul(gradHOutReg, gradYReg[0], hPostWeight[0], mask);
#pragma unroll
for (uint16_t head = 1; head < HEADS; ++head) {
    Reg::MulAddDst(gradHOutReg, gradYReg[head], hPostWeight[head], mask);
}
Reg::Cast<T, float, DOWN>(valueB16Reg, gradHOutReg, mask);
Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(
    gradHOutAddress + block * 64, valueB16Reg, mask);

#pragma unroll
for (uint16_t row = 0; row < HEADS; ++row) {
    Reg::MulAddDst(gradHPostCorrection[row], gradYReg[row], hOutReg, accumulatorMask);
    Reg::Add(nextGradHPostSum, gradHPostAccumulator[row],
        gradHPostCorrection[row], accumulatorMask);
    Reg::Sub(sumDifference, gradHPostAccumulator[row], nextGradHPostSum, accumulatorMask);
    Reg::Add(gradHPostCorrection[row], sumDifference, gradHPostCorrection[row], accumulatorMask);
    Reg::Move(gradHPostAccumulator[row], nextGradHPostSum);
    if constexpr (IS_HRES) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(hResWeightReg,
            hResAddress + row * HEADS);
        Reg::Mul(gradXReg, gradYReg[0], hResWeightReg, mask);
#pragma unroll
        for (uint16_t col = 1; col < HEADS; ++col) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(hResWeightReg,
                hResAddress + row * HEADS + col);
            if constexpr (std::is_same<T, half>::value) {
                Reg::Mul(gradXProduct, gradYReg[col], hResWeightReg, mask);
                Reg::Add(gradXReg, gradXReg, gradXProduct, mask);
            } else {
                Reg::MulAddDst(gradXReg, gradYReg[col], hResWeightReg, mask);
            }
        }
        Reg::Cast<T, float, DOWN>(valueB16Reg, gradXReg, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(
            gradXAddress + row * stride + block * 64, valueB16Reg, mask);
    }
}
```

`grad_h_post` 留在每 head 的 64 元素累加器中，token 结束后由 `ReduceGradHPost` 统一归约写出。`packedGradY` 通过 `DataCopyGradYToL1` 写入 Cube L1 双缓冲，实现 `grad_y` 一次读入供四个输出复用。

### 双缓冲队列与跨核同步

Vector 为 `gradY`、`hOut`、`gradHOut`、`hPost`、`gradX` 和 `packedGradYQueue_` 配置双缓冲，通过 cross-core flag 与 Cube 协调 L1 缓冲复用，用 `DataCopyPad` 处理尾块。

```cpp
TQue<QuePosition::VECIN, 1> gradYQueue_, hOutQueue_, hResQueue_, hPostQueue_;
TQue<QuePosition::VECOUT, 1> gradXQueue_, gradHOutQueue_;
TQue<QuePosition::VECOUT, 1> gradHPostQueue_;
TQue<QuePosition::VECOUT, 1> packedGradYQueue_;
```

### tileD 选择与配置取舍

主机侧在 BF16 优化范围内（Ascend 950、2048 至 49152 个 token、`N=4`、`h_res` 存在、`D∈{2560, 5120, 6144, 7168}`）先按 UB 和 L1 算出保守 `v1_tile`，再交给 [cost_model.hpp](../../../kernels/include/xpu_kernels/mhc_post_backward/cost_model.hpp) 评估 64 对齐候选块宽。

```cpp
in.totalItems=tokens; in.n=4; in.d=d; in.aicCores=runtime.device.get_num_cube_cores();
in.group=4; in.baseK=base_k; in.ubSize=ub; in.l1Size=l1;
in.fixedUb=fixed; in.bytesPerK=per_k; in.v1Tile=v1_tile;
selected_tile=optiling::mhc_adaptive::SelectTileDAdaptive(in).tileD;
```

模型综合估算 AIV 与 AIC 搬运计算链、GM 读写下限和每 tile 跨核同步开销，预测收益低于 2% 时保留 `v1_tile`。较大 `tileD` 减少同步次数但多占 UB 和 L1，较小 `tileD` 易适配尾块但增加同步边界。

## 实测结果

在 Ascend 950DT 的 16 组 BF16 形状上，XPU 相对 CANN 原生 `aclnnMhcPostBackward` 加速 2.22× 至 3.31×。`2048×4×6144` 由 295.69 μs 降至 89.44 μs（3.31×），`32768×4×6144` 由 4678.83 μs 降至 1736.37 μs（2.69×）。NVIDIA L20X（TileLang）在对应两组上的 NCU 内核耗时分别为 93.06 μs 和 1330.08 μs。

![mHC Post Backward 实测性能](../../assets/benchmark-mhc.png)

<!-- BEGIN measured-performance -->

### Ascend 950DT 与 NVIDIA L20X · BF16

NPU 对比 CANN `aclnnMhcPostBackward` 与本库内核。GPU 列为 NVIDIA L20X 上 DeepSeek TileKernels 的 TileLang 实现。耗时单位为 μs。

每组预热 20 次，取后续 5 次内核耗时的中位数。msprof 读取 `MIX_AIC` 的 `Task Duration(us)`，Nsight Compute 读取 `gpu__time_duration.sum` 并将 ns 换算成 μs。连续调用复用缓冲区。NCU 使用 kernel replay，cache-control 和 clock-control 均为 none。

| Shape | NPU 950DT（原生） | NPU 950DT（优化） | GPU L20X（TileLang） |
|---|---:|---:|---:|
| 2048 × 4 × 2560 | 125.430 | 43.167 | 41.120 |
| 2048 × 4 × 5120 | 205.597 | 75.942 | 78.816 |
| 2048 × 4 × 6144 | 295.689 | 89.442 | 93.056 |
| 2048 × 4 × 7168 | 329.050 | 120.865 | 104.864 |
| 8192 × 4 × 2560 | 502.189 | 187.783 | 143.136 |
| 8192 × 4 × 5120 | 815.806 | 367.347 | 281.248 |
| 8192 × 4 × 6144 | 1174.600 | 439.071 | 337.216 |
| 8192 × 4 × 7168 | 1304.922 | 522.717 | 394.592 |
| 32768 × 4 × 2560 | 2000.422 | 738.546 | 550.816 |
| 32768 × 4 × 5120 | 3242.825 | 1455.092 | 1106.240 |
| 32768 × 4 × 6144 | 4678.831 | 1736.369 | 1330.080 |
| 32768 × 4 × 7168 | 5199.662 | 2076.415 | 1558.304 |
| 2 × 1024 × 4 × 6144 | 295.395 | 89.943 | 89.888 |
| 3 × 1024 × 4 × 6144 | 445.595 | 172.502 | 132.256 |
| 2 × 4096 × 4 × 6144 | 1174.741 | 442.260 | 336.544 |
| 3 × 8192 × 4 × 6144 | 3513.410 | 1337.927 | 998.720 |

三维输入为 `T×4×D`，四维输入为 `B×S×4×D`，其中 `T = B×S`。NPU 两种实现共用输入。GPU 按相同分布独立生成输入。

### 运行环境

| 项目 | NPU | GPU |
|---|---|---|
| 设备 | Ascend950DT_9582 | NVIDIA L20X，CC 9.0 |
| PyTorch | 2.9.0+cpu | 2.13.0+cu126 |
| 运行环境 | torch_npu 2.9.0.post7.dev20260817，CANN 9.2.0 B096 | CUDA runtime 12.6，NVCC 12.8，TileLang 0.1.15 |
| 原始内核样本 | 原生 400 条、优化 400 条 | TileLang 400 条 |

### 复现

在 GPU 上先检查输出，再采集调用时间和内核时间。

```bash
python -m xpu_kernels.cli test --device cuda --operator mhc_post_backward
python -m xpu_kernels.cli bench --device cuda --operator mhc_post_backward \
  --warmup 20 --batches 10 --iterations-per-batch 50 \
  --output results/benchmarks/mhc-post-backward-gpu-tilelang.jsonl
python tools/profile_mhc_gpu.py --output results/profiles/mhc-gpu --records results/benchmarks/mhc-post-backward-gpu-ncu.jsonl
```

在 NPU 上先手动加载 CANN 环境。

```bash
python -m xpu_kernels.cli test --device npu --operator mhc_post_backward
python -m xpu_kernels.cli bench --device npu --operator mhc_post_backward \
  --warmup 20 --batches 10 --iterations-per-batch 50 \
  --output results/benchmarks/mhc-post-backward-npu-mainline.jsonl
python tools/profile_mhc_matrix.py --output results/profiles/mhc-matrix
```

每次采集使用新的 profiler 输出目录。`bench` 另存 Event 调用时间，包含四个输出的分配过程和可能的 CPU 提交间隙。

### 数据来源

- [NPU 内核统计](../../../results/benchmarks/mhc-post-backward-msprof.jsonl) · [原生样本](../../performance/data/mhc-mainline-native.csv) · [优化样本](../../performance/data/mhc-mainline-optimized.csv)
- [GPU 内核统计](../../../results/benchmarks/mhc-post-backward-gpu-ncu.jsonl) · [NCU 样本](../../performance/data/mhc-gpu-tilelang.csv)
- Event 调用记录见 [NPU](../../../results/benchmarks/mhc-post-backward-npu-mainline.jsonl) · [GPU](../../../results/benchmarks/mhc-post-backward-gpu-tilelang.jsonl)
- [算子公式、适用范围与调用示例](README.md)

<!-- END measured-performance -->

## 精度验证

`h_res`、`h_post` 及其梯度保持 FP32，`x`、`grad_y`、`h_out`、`grad_x`、`grad_h_out` 保持输入精度（FP16 或 BF16）。Vector 转 FP32 乘加后再把 `grad_x`、`grad_h_out` 转回输入精度，Cube L0C 与 `grad_h_res` 使用 FP32。`grad_h_post` 的长维归约为每 head 保留 64 个和与 64 个补偿项并在 `ReduceGradHPostVF` 合并，降低长归约舍入误差。

16 个实测 shape 在首尾及内部共 6 个 token 上对照独立 CPU FP64 参考 [mhc_post_backward_golden.py](../../../src/xpu_kernels/mhc_post_backward_golden.py) 校验全部四个输出，该参考同时与 PyTorch autograd 核对。设备单元测试另覆盖代表形状的全量输出、三维与四维布局、非默认 stream 和输出复用。
