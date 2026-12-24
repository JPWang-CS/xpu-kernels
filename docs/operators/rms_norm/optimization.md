# RMSNorm 优化方案

行宽为 20480 时，把一整行 40 KiB 的 BF16 输入 `x` 留在片上缓冲，供平方和归约与缩放输出复用，这样只需从全局内存读取一次 `x`。

[接口与示例](README.md) · [实测结果](#实测结果) · [精度验证](#精度验证)

## 计算与瓶颈

RMSNorm 按依赖分成归约与缩放输出两步。

$$
\sum_d x_d^2 \longrightarrow r=\frac{1}{\sqrt{(\sum_d x_d^2)/D+\varepsilon}},
\qquad (x,r,\gamma)\longrightarrow y.
$$

只有读完一整行 `20480` 个元素才能算出该行唯一的 `rstd`。CANN 主线分段实现把 UB 留给当前分段和临时量，算完 `rstd` 后必须再次从 GM 读入 `x` 计算 `y`。

![RMSNorm 的整行复用、归约与输出数据流](figures/dataflow.png)

图中 GM 为全局内存，UB 为 Vector 核内片上缓冲，MTE2 搬入数据，Vector 完成归约与缩放，MTE3 写回 `y` 和 `rstd`。第二条 `x` 箭头表示复用片上已有行。

只计 `x` 与 `y`（忽略 `gamma`、`rstd` 与缓存命中），BF16 两遍读 `x` 加写一遍 `y` 的理论请求量为 `6MD`，留整行后降为 `4MD`。`2048×20480` 由 240 MiB 降至 160 MiB，`4096×20480` 由 480 MiB 降至 320 MiB，理论流量比为 1.5×。

## 优化方案

### 40 KiB 行槽与片上预算

一行 `20480` 个 BF16 元素正好占 `20480 × 2 = 40960` 字节（40 KiB），换成 FP32 则要占 80 KiB。核内选择按 BF16 保留整行 `x`，算到对应分段时再在寄存器内转 FP32，从而把多个 `x` 行槽、`gamma` 与 `y` 缓冲全部放进 204.75 KiB 的 UB 预算中（KiB 按 1024 字节计）。

| 缓冲用途 | M=2048 | M=4096 |
|---|---:|---:|
| x 行槽 | 2×40 KiB | 3×40 KiB |
| gamma | 40 KiB | 40 KiB |
| y 输出缓冲 | 2×40 KiB | 2×20 KiB |
| 归约工作区、三级小计、rstd 等 | 4.75 KiB | 4.75 KiB |
| 合计 | **204.75 KiB** | **204.75 KiB** |

`M=4096` 将两个 `y` 缓冲从整行缩成半行，腾出 40 KiB 放第三个 `x` 行槽以提前发出后续行搬运。每次启动 64 个 Vector 核，每核分别处理 32 行或 64 行，进入行循环前每核只加载一次 `gamma`。主机侧路由见 [csrc/ascend/rms_norm.cpp](../../../csrc/ascend/rms_norm.cpp) 与 [kernel.hpp](../../../kernels/include/xpu_kernels/rms_norm/kernel.hpp)。

```cpp
const int slots = rows == 2048 ? 2 : 3;
```

### 行槽预取与消费顺序

两行槽先搬第 0 行，处理当前行时发出下一行搬入。三行槽先准备前两行，循环内提前发出第三行搬入，给 MTE2 搬运和 Vector 计算留出重叠窗口。

```cpp
CopyInX(nextRow++);  // prime row 0
if (nextRow < rowWork) {
    CopyInX(nextRow++);  // prime row 1 before taking row 0
}
uint32_t rstdCount = 0;
while (rstdCount < rowWork) {
    LocalTensor<DX> xLocal = inQueueX.DeQue<DX>();
    if (nextRow < rowWork) {
        CopyInX(nextRow++);
    }
```

当前行 `xLocal` 必须依次完成平方和归约和 `y` 计算两个消费者后才释放回队列，行内依赖顺序保持不变。

```cpp
ComputeFormerForRow(currentWork, xLocal);
ComputeRstdAndPack(currentWork, resultRows, rstdCount);
PipeBarrier<PIPE_V>();

ComputeYForRow(xLocal, gammaLocal, currentWork, rstdCount);
inQueueX.FreeTensor(xLocal);
```

### 分段归约与 Vector 侧 rstd 打包

整行 `x` 留在 UB 后，平方和归约沿用已验证的三段切分顺序，三段之和恰好覆盖 `20480` 个元素。

| x 范围 | 元素数 | 代码中的归约参数 |
|---|---:|---:|
| `[0,8192)` | 8192 | `powerSplit=4096` |
| `[8192,12288)` | 4096 | `powerSplit=4096` |
| `[12288,20480)` | 8192 | `powerSplit=8192` |

```cpp
ComputeFormerHandle(tempLocal, xLocal, workLocal, 0, 0, 8192, 4096);
ComputeFormerHandle(tempLocal, xLocal, workLocal, 8192, 1, 4096, 4096);
ComputeSum(level1Local, tempLocal, level1, SUM_COUNT);
++level1;
ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);

ComputeFormerHandle(level1Local, xLocal, workLocal, 12288, level1, 8192, 8192);
```

求得整行平方和后，Vector 管线直接算出 `rstd`，一份留给本行 `y` 计算，另一份按行写入打包缓冲 `resultRows`，整批行结束后统一写回 GM，省去逐行在 Vector 与 Scalar 间交接。

```cpp
Muls(srcReg, srcReg, avgFactor, maskReg);
Adds(dstReg, srcReg, epsilon, maskReg);
Sqrt(sqrtReg, dstReg, maskReg);
Duplicate(srcReg, float(1.0), maskReg);
Div(dstReg, srcReg, sqrtReg, maskReg);
DataCopy(rstdLocalAddr, dstReg, maskReg);
DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(resultRowsAddr + row, dstReg, maskOne);
```

### 输出缓冲与预转取舍

`ComputeLatterY` 将 `x` 与 `gamma` 转为 FP32，按 `x * rstd` 再乘 `gamma` 计算后转回 BF16。两行槽一次写出整行 `20480` 元素，三行槽分两次每次写出半行 `10240` 元素。

```cpp
ComputeLatterY<DX, DG>(xView, gammaView, yLocal, rstdLocal, 0, calCount,
                       static_cast<uint8_t>(IS_GEMMA));
outQueueY.EnQue<DX>(yLocal);
yLocal = outQueueY.DeQue<DX>();
DataCopyImpl<DX>(yGm[static_cast<uint64_t>(row) * numCol + offset], yLocal, 1, count, 0, 0);
outQueueY.FreeTensor(yLocal);
```

三行槽增加了 `y` 的分段搬出次数以换取更早预取。`gamma` 和 `x` 都按 BF16 保存，转成 FP32 后每行会多占 40 KiB。优化路径仅覆盖 Ascend 950 连续 BF16、`D=20480`、`M∈{2048, 4096}`、`eps=1e-5`，其余输入回落 CANN 主线。

## 实测结果

在 Ascend 950DT 上对比 CANN 原生实现与本库实现，`2048×20480` 由 82.89 μs 降至 51.27 μs（1.62×），`4096×20480` 由 202.72 μs 降至 106.31 μs（1.91×）。

![RMSNorm 原生与优化的同条件内核耗时](../../assets/benchmark-rmsnorm.png)

<!-- BEGIN measured-performance -->

### Ascend 950DT · BF16

CANN 原生实现调用 `torch_npu.npu_rms_norm`，本库调用 `rms_norm`。两者共用输入，各预热 20 次，取后续 20 次 msprof `Task Duration(us)` 的中位数。对应内核为 `RmsNorm` 和 `rms_norm`，耗时单位为 μs。

| Shape | 原生 | 优化 | 加速比 |
|---|---:|---:|---:|
| 2048 × 20480 | 82.89 | 51.27 | 1.62× |
| 4096 × 20480 | 202.72 | 106.31 | 1.91× |

### 复现

```bash
python -m xpu_kernels.profile_matrix --operator rms_norm --output runs/profile/rms_norm
```

[内核样本](../../../results/benchmarks/rms_norm-msprof.jsonl) · [测量方法](../../benchmarking.md)

<!-- END measured-performance -->

## 精度验证

归约加法顺序会影响 FP32 舍入。此前尝试的四链和八链长累加方案，在 42 组测试中各有 5 组输入的 `rstd` 未过精度标准 2.1，最大 RMSE 误差比分别约为 4.70 和 2.20，因此未保留。

最终实现沿用 `8192 + 4096 + 8192` 三段归约，并对 BF16 `y` 和 FP32 `rstd` 分别验收，防止 `y` 转回 BF16 掩盖 `rstd` 偏差。42 组输入（12 组优化、30 组主线，共 84 个输出）对照 FP64 参考值与同输入 NVIDIA L20X 实跑结果全部通过精度标准 2.1，结果见 [rmsnorm-cann-precision21.json](../../performance/data/rmsnorm-cann-precision21.json)。
