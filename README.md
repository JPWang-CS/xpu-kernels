<div align="center">

<img src="docs/assets/xpu-kernels-banner.png" width="100%" alt="xpu-kernels · GPU / NPU Kernel Library">

[**性能实测**](#benchmarks)　 ·　 [**全部算子**](#operators)　 ·　 [**快速上手**](#quick-start)　 ·　 [**复现实验**](docs/benchmarking.md)　 ·　 [**开发指南**](docs/repository-layout.md)

</div>

面向大模型训练和推理的 PyTorch 算子库。GPU 端使用 CUDA C++、Triton 和 TileLang，昇腾端通过 DeepJIT 编译仓内 Ascend C 内核。

<!-- BEGIN homepage-performance -->
<a id="benchmarks"></a>

## 性能实测

**Ascend 950DT**　/　10 个算子　/　36 组输入　/　msprof 内核耗时中位数，越低越快

![原生与 XPU 内核耗时，各面板独立刻度](docs/assets/benchmark-featured.png)

| 算子 | 典型输入 | 类型 | 内核耗时 | 输入组数 |
| :--- | :--- | :--- | ---: | ---: |
| [RMSNorm](docs/operators/rms_norm/optimization.md) | 2048×20480 | BF16 | 82.89 → 51.27 μs · **1.62×** | 2 |
| [mHC Post Backward](docs/operators/mhc_post_backward/optimization.md) | 2048×4×6144 | BF16 | 295.69 → 89.44 μs · **3.31×** | 16 |
| [Quant Payload](docs/operators/fused_quant_payload/optimization.md) | 16×2560 | BF16 | **3.73 μs** | 1 |
| [Send Slots](docs/operators/fused_send_slots/optimization.md) | 256×2560 | BF16 | **3.33 μs** | 1 |
| [Owner Combine](docs/operators/fused_owner_combine/optimization.md) | 2×16×8×2560 | BF16 | **3.45 μs** | 1 |
| [GEMM SYRK](docs/operators/gemm_syrk/optimization.md) | 2624×7168 | BF16 | **143.03 μs** | 3 |
| [Muon Gram-NS](docs/operators/muon_gram_ns/optimization.md) | 256×512 | BF16 | **100.43 μs** | 4 |
| [Engram mHC](docs/operators/engram_mhc/optimization.md) | 4096×4×3584 · K=3840 | BF16 | **1513.88 μs** | 3 |
| [Engram mHC Backward](docs/operators/engram_mhc_backward/optimization.md) | 512×4×512 · K=512 | BF16 | **63.77 μs** | 2 |
| [Grouped Matmul + GeLU + MXFP8](docs/operators/grouped_matmul_activation_quant/optimization.md) | 1024×1024 · N=1024 · E=2 | MXFP8 | **16.56 μs** | 3 |

箭头表示原生 → 最优实现。Muon 计入必要的转置内核。K 为记忆向量宽度，N 为输出宽度，E 为专家数。[测量方法](docs/benchmarking.md#ascend-内核采集矩阵)

<details>
<summary><b>展开全部输入</b> · Ascend 950DT 36 组 · NVIDIA L20X 16 组</summary>

**RMSNorm** · 2 组输入

| 输入规模 | 950DT 原生 | 950DT 最优 | 加速比 |
| :--- | ---: | ---: | ---: |
| 2048×20480 | 82.89 μs | 51.27 μs | 1.62× |
| 4096×20480 | 202.72 μs | 106.31 μs | 1.91× |

**mHC Post Backward** · 16 组输入

| 输入规模 | 950DT 原生 | 950DT 最优 | 加速比 | L20X TileLang |
| :--- | ---: | ---: | ---: | ---: |
| 2048×4×2560 | 125.43 μs | 43.17 μs | 2.91× | 41.12 μs |
| 2048×4×5120 | 205.60 μs | 75.94 μs | 2.71× | 78.82 μs |
| 2048×4×6144 | 295.69 μs | 89.44 μs | 3.31× | 93.06 μs |
| 2048×4×7168 | 329.05 μs | 120.86 μs | 2.72× | 104.86 μs |
| 8192×4×2560 | 502.19 μs | 187.78 μs | 2.67× | 143.14 μs |
| 8192×4×5120 | 815.81 μs | 367.35 μs | 2.22× | 281.25 μs |
| 8192×4×6144 | 1174.60 μs | 439.07 μs | 2.68× | 337.22 μs |
| 8192×4×7168 | 1304.92 μs | 522.72 μs | 2.50× | 394.59 μs |
| 32768×4×2560 | 2000.42 μs | 738.55 μs | 2.71× | 550.82 μs |
| 32768×4×5120 | 3242.82 μs | 1455.09 μs | 2.23× | 1106.24 μs |
| 32768×4×6144 | 4678.83 μs | 1736.37 μs | 2.69× | 1330.08 μs |
| 32768×4×7168 | 5199.66 μs | 2076.41 μs | 2.50× | 1558.30 μs |
| 2×1024×4×6144 | 295.39 μs | 89.94 μs | 3.28× | 89.89 μs |
| 3×1024×4×6144 | 445.60 μs | 172.50 μs | 2.58× | 132.26 μs |
| 2×4096×4×6144 | 1174.74 μs | 442.26 μs | 2.66× | 336.54 μs |
| 3×8192×4×6144 | 3513.41 μs | 1337.93 μs | 2.63× | 998.72 μs |

L20X 数据来自 Nsight Compute。加速比只比较 950DT 上的两种实现。

**Quant Payload** · 1 组输入

| 输入规模 | 950DT XPU |
| :--- | ---: |
| 16×2560 | 3.73 μs |

**Send Slots** · 1 组输入

| 输入规模 | 950DT XPU |
| :--- | ---: |
| 256×2560 | 3.33 μs |

**Owner Combine** · 1 组输入

| 输入规模 | 950DT XPU |
| :--- | ---: |
| 2×16×8×2560 | 3.45 μs |

**GEMM SYRK** · 3 组输入

| 输入规模 | 950DT XPU |
| :--- | ---: |
| 513×512 | 8.69 μs |
| 2×256×512 | 6.43 μs |
| 2624×7168 | 143.03 μs |

**Muon Gram-NS** · 4 组输入

| 输入规模 | 950DT XPU |
| :--- | ---: |
| 128×64 | 55.93 μs |
| 64×128 | 59.45 μs |
| 2×128×128 | 102.44 μs |
| 256×512 | 100.43 μs |

**Engram mHC** · 3 组输入

| 输入规模 | 950DT XPU |
| :--- | ---: |
| 1024×4×3584 · K=3840 | 407.29 μs |
| 2048×4×3584 · K=3840 | 846.93 μs |
| 4096×4×3584 · K=3840 | 1513.88 μs |

**Engram mHC Backward** · 2 组输入

| 输入规模 | 950DT XPU |
| :--- | ---: |
| 256×4×256 · K=256 | 28.04 μs |
| 512×4×512 · K=512 | 63.77 μs |

**Grouped Matmul + GeLU + MXFP8** · 3 组输入

| 输入规模 | 950DT XPU |
| :--- | ---: |
| 256×256 · N=256 · E=2 | 13.00 μs |
| 512×512 · N=512 · E=2 | 10.23 μs |
| 1024×1024 · N=1024 · E=2 | 16.56 μs |

</details>

<a id="operators"></a>

## 算子目录

| 领域 | Python API | 功能 | 目标设备 |
| :--- | :--- | :--- | :--- |
| **归一化** | [`rms_norm`](docs/operators/rms_norm/README.md) | [RMS 归一化](docs/operators/rms_norm/optimization.md) | GPU · NPU |
| **mHC** | [`mhc_post_backward`](docs/operators/mhc_post_backward/README.md) | [mHC 四路梯度](docs/operators/mhc_post_backward/optimization.md) | GPU · NPU |
| **MoE** | [`fused_quant_payload`](docs/operators/fused_quant_payload/README.md) | [量化与通信打包](docs/operators/fused_quant_payload/optimization.md) | NPU |
|  | [`fused_send_slots`](docs/operators/fused_send_slots/README.md) | [专家结果槽位整理](docs/operators/fused_send_slots/optimization.md) | NPU |
|  | [`fused_owner_combine`](docs/operators/fused_owner_combine/README.md) | [专家输出加权合并](docs/operators/fused_owner_combine/optimization.md) | NPU |
|  | [`grouped_matmul_activation_quant`](docs/operators/grouped_matmul_activation_quant/README.md) | [分组矩阵乘、GeLU 与 MX 量化](docs/operators/grouped_matmul_activation_quant/optimization.md) | Ascend 950 |
| **矩阵计算** | [`gemm_syrk`](docs/operators/gemm_syrk/README.md) | [对称自乘与残差融合](docs/operators/gemm_syrk/optimization.md) | Ascend 950 |
| **优化器** | [`muon_gram_ns`](docs/operators/muon_gram_ns/README.md) | [Muon 五轮正交化](docs/operators/muon_gram_ns/optimization.md) | Ascend 950 |
| **Engram** | [`engram_mhc`](docs/operators/engram_mhc/README.md) | [Engram 四路残差融合](docs/operators/engram_mhc/optimization.md) | Ascend 950 |
|  | [`engram_mhc_backward`](docs/operators/engram_mhc_backward/README.md) | [Engram 四路残差反向](docs/operators/engram_mhc_backward/optimization.md) | Ascend 950 |

[接口与验证状态](docs/operators/README.md)　·　[测试与性能分析](docs/benchmarking.md)
<!-- END homepage-performance -->

<a id="quick-start"></a>

## 快速上手

```bash
git clone --recurse-submodules https://github.com/JPWang-CS/xpu-kernels.git
cd xpu-kernels
```

| 平台 | 安装 | 构建 |
| :--- | :--- | :--- |
| NVIDIA GPU | `python -m pip install -e '.[gpu]'` | `xpu-kernels build --backend gpu` |
| 昇腾 NPU | `python -m pip install -e .` | `xpu-kernels build --backend npu` |

NPU 需先配好 torch_npu 并手动加载 CANN。[环境与版本要求](docs/getting-started.md)

```python
import torch
from xpu_kernels import rms_norm

x = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
weight = torch.ones(x.size(-1), device=x.device, dtype=x.dtype)
y = rms_norm(x, weight)
```

## 许可证

[Apache-2.0](LICENSE)　·　[第三方源码及许可范围](THIRD_PARTY_NOTICES.md)
