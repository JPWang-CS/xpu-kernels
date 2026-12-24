<div align="center">

<img src="docs/assets/xpu-kernels-banner.png" width="100%" alt="xpu-kernels · GPU / NPU Kernel Library">

**面向大模型训练与推理的 PyTorch 算子库**

[快速上手](#quick-start)　 ·　 [性能对比](#benchmarks)　 ·　 [API 文档](docs/operators/README.md)　 ·　 [开发指南](docs/repository-layout.md)

</div>

<a id="quick-start"></a>

## 快速上手

RMSNorm 和 mHC Post Backward 按输入设备选择后端，其他算子面向昇腾。昇腾端使用 DeepJIT 编译 Ascend C，NVIDIA 端支持 CUDA C++、Triton 和 TileLang。

```bash
git clone --recurse-submodules https://github.com/JPWang-CS/xpu-kernels.git
cd xpu-kernels
```

<details>
<summary><b>Ascend NPU</b> · 安装与构建</summary>

先安装匹配的 PyTorch 和 torch_npu，手动加载 CANN 环境。

```bash
python -m pip install -e .
xpu-kernels build --backend npu
```

</details>

<details>
<summary><b>NVIDIA GPU</b> · 安装与构建</summary>

```bash
python -m pip install -e '.[gpu]'
xpu-kernels build --backend gpu
```

</details>

下面以昇腾上的 [RMSNorm](docs/operators/rms_norm/README.md) 为例。

```python
import torch
import torch_npu
from xpu_kernels import rms_norm

x = torch.randn(2048, 20480, device="npu", dtype=torch.bfloat16)
weight = x.new_ones((x.size(-1),))
y = rms_norm(x, weight)
```

[环境要求与 GPU 示例 →](docs/getting-started.md)

<!-- BEGIN homepage-performance -->
<a id="benchmarks"></a>

## Ascend 950DT 性能

![RMSNorm 和 mHC Post Backward 与 CANN 原生内核对照](docs/assets/benchmark-featured.png)

<a id="operators"></a>

### 算子一览

点击算子名查看接口，点击倍数查看优化方法。

| 算子 | 典型输入 | 对照 | 基线 μs | 本库 μs | 加速比 |
| :--- | :--- | :--- | ---: | ---: | ---: |
| [RMSNorm](docs/operators/rms_norm/README.md) | BF16 · 2048×20480 | CANN | 82.89 | 51.27 | [**1.62×**](docs/operators/rms_norm/optimization.md) |
| [mHC Post Backward](docs/operators/mhc_post_backward/README.md) | BF16 · 2048×4×6144 | CANN | 295.69 | 89.44 | [**3.31×**](docs/operators/mhc_post_backward/optimization.md) |
| [GEMM SYRK](docs/operators/gemm_syrk/README.md) | BF16 · 5×4608×7168 | CANN 矩阵乘 | 3556.11 | 1918.30 | [**1.85×**](docs/operators/gemm_syrk/optimization.md) |
| [Grouped MM + GeLU + MXFP8](docs/operators/grouped_matmul_activation_quant/README.md) | MXFP8 · 4096×3584 · N=3584 · E=2 | CANN | 146.04 | 140.49 | [**1.04×**](docs/operators/grouped_matmul_activation_quant/optimization.md) |
| [Quant Payload](docs/operators/fused_quant_payload/README.md) | BF16 · 16×2560 | 单算子拼接 | 53.19 | 3.70 | [**14.39×**](docs/operators/fused_quant_payload/optimization.md) |
| [Send Slots](docs/operators/fused_send_slots/README.md) | BF16 · 256×2560 | 单算子拼接 | 22.52 | 3.46 | [**6.51×**](docs/operators/fused_send_slots/optimization.md) |
| [Owner Combine](docs/operators/fused_owner_combine/README.md) | BF16 · 2×16×8×2560 | 单算子拼接 | 32.59 | 3.54 | [**9.21×**](docs/operators/fused_owner_combine/optimization.md) |
| [Muon Gram-NS](docs/operators/muon_gram_ns/README.md) | BF16 · 2304×7168 | 单算子拼接 | 2814.36 | 1415.37 | [**1.99×**](docs/operators/muon_gram_ns/optimization.md) |
| [Engram mHC](docs/operators/engram_mhc/README.md) | BF16 · 4096×4×3584 | 单算子拼接 | 4823.06 | 1515.00 | [**3.18×**](docs/operators/engram_mhc/optimization.md) |
| [Engram mHC Backward](docs/operators/engram_mhc_backward/README.md) | BF16 · 1024×4×3584 | 单算子拼接 | 2965.11 | 653.44 | [**4.54×**](docs/operators/engram_mhc_backward/optimization.md) |

**GEMM SYRK** 在 11 组模型尺寸上相对 `torch.matmul` 达到 **1.72×–1.89×**。

**慢于基线的输入**　Grouped MM + GeLU + MXFP8 `4096×7168 · N=4608 · E=2` 为 0.91×。

加速比 = 基线 ÷ 本库。优先对照 CANN 原生算子。无等价接口时，使用同卡单算子拼接。msprof 统计每次调用的内核耗时之和，取中位数，不含主机调度。

[查看全部 41 组输入与 GPU 数据 →](docs/performance/kernel-matrix.md)　·　[对照代码](src/xpu_kernels/_profile_baselines.py)　·　[复现实验](docs/benchmarking.md#同卡配对测量)
<!-- END homepage-performance -->

## 参与开发

[新增算子](docs/repository-layout.md)　·　[精度与性能测试](docs/benchmarking.md)　·　[Apache-2.0](LICENSE)　·　[第三方许可](THIRD_PARTY_NOTICES.md)
