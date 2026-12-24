<div align="center">

<img src="docs/assets/xpu-kernels-masthead.png" alt="xpu-kernels — GPU / NPU Kernel Library" width="640" />

[安装与使用](#quick-start) &nbsp;·&nbsp; [算子实测](#operators) &nbsp;·&nbsp; [精选性能](#benchmarks) &nbsp;·&nbsp; [复现](docs/benchmarking.md)

</div>

NVIDIA GPU 与昇腾 NPU 算子库，面向训练和推理中的高性能张量算子。提供统一 Python API、设备实现、独立数值参考与可复现的正确性和性能测量。

<a id="quick-start"></a>

## 安装与最小示例

```bash
git clone --recurse-submodules https://github.com/JPWang-CS/xpu-kernels.git
cd xpu-kernels
python -m pip install -e '.[gpu,mhc-gpu,dev]'  # NVIDIA GPU，含 mHC
```

昇腾 NPU 环境先手动 source 所选 CANN，再执行 `python -m pip install -e '.[dev]'`。依赖、工具链与构建说明见[安装指南](docs/getting-started.md)。

```python
import torch
from xpu_kernels import rms_norm

x = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
weight = torch.ones(4096, device=x.device, dtype=x.dtype)
y = rms_norm(x, weight)
```

<a id="operators"></a>

<!-- BEGIN homepage-performance -->
## 算子实测

点击算子名查看接口，点击功能查看优化设计与完整测量。每个算子选取一个典型输入，展示相同设备、精度和计时条件下耗时中位数最低的已验证实现。

| 算子 | 功能与方案 | 典型输入 | 设备与计时 | 原生 → 最优 (μs) | 加速比 |
| --- | --- | --- | --- | --- | --- |
| [`rms_norm`](docs/operators/rms_norm/README.md) | [RMS 归一化 · `optimized`](docs/operators/rms_norm/optimization.md) | 2048×20480 | 950DT · BF16 · Event | 83.16 → 48.53 | 1.71× |
| [`mhc_post_backward`](docs/operators/mhc_post_backward/README.md) | [mHC 四路梯度 · `optimized`](docs/operators/mhc_post_backward/optimization.md) | 2048×4×6144 | 950DT · BF16 · Kernel | 295.69 → 89.44 | 3.31× |

Event 衡量整次调用，Kernel 衡量设备内核。加速比按未舍入的耗时中位数计算。[测量方法](docs/benchmarking.md) · [完整索引](docs/operators/README.md)

<a id="benchmarks"></a>

## 精选性能

![各算子典型输入下的原生与最优耗时](docs/assets/benchmark-featured.png)

[RMSNorm](docs/operators/rms_norm/optimization.md) · [mHC Post Backward](docs/operators/mhc_post_backward/optimization.md)
<!-- END homepage-performance -->

## 仓库结构

```text
src/xpu_kernels/                 Python API、设备选择与独立数值参考
csrc/                           CUDA / Ascend C 的主机侧接口
kernels/include/xpu_kernels/    Ascend C 设备代码，按算子分目录
tests/                          正确性与接口测试
tools/                          性能采集、结果整理与统一绘图
docs/operators/
  <operator>/
    README.md                   功能、公式、接口、范围和运行方法
    optimization.md             优化设计、关键代码、数据流和实测结果
    figures/                    算子配图
```

构建、测试和新增算子的方法见[开发说明](docs/repository-layout.md)。

## License

公共代码采用 [Apache-2.0](LICENSE)；DeepSeek TileKernels GPU 源码保留随附的 [MIT License](src/xpu_kernels/backends/_tilekernels/LICENSE)；CANN 衍生的 NPU 内核保留 [CANN Open Software License 2.0](kernels/include/xpu_kernels/rms_norm/LICENSE)。NPU JIT 运行时使用 [DeepJIT](https://github.com/deepseek-ai/DeepJIT)。[第三方说明](THIRD_PARTY_NOTICES.md)
