<div align="center">

<img src="docs/assets/xpu-kernels-masthead.png" width="360" alt="xpu-kernels · GPU / NPU Kernel Library">

**面向 PyTorch 的训练与推理算子**

[性能实测](#benchmarks)　·　[算子目录](#operators)　·　[快速上手](#quick-start)　·　[开发指南](docs/repository-layout.md)

</div>

<!-- BEGIN homepage-performance -->
<a id="benchmarks"></a>

## 性能实测

![Ascend 950DT 上的 RMSNorm 与 mHC Post Backward 耗时对比](docs/assets/benchmark-featured.png)

| 算子 | 典型输入 | 设备与计时 | 原生 → 最优 (μs) | 加速比 |
| :--- | :--- | :--- | ---: | ---: |
| [RMSNorm](docs/operators/rms_norm/optimization.md) | 2048×20480 | 950DT · BF16 · Event | 83.16 → 48.53 | **1.71×** |
| [mHC Post Backward](docs/operators/mhc_post_backward/optimization.md) | 2048×4×6144 | 950DT · BF16 · Kernel | 295.69 → 89.44 | **3.31×** |

Event 记录流上一次调用的耗时，Kernel 仅统计设备内核。加速比按同一行的耗时中位数计算。[复现方法](docs/benchmarking.md)

### Ascend 950DT · DeepJIT 单次调用

| 算子 | 输入规模 | 数据类型 | Event 中位数 |
| :--- | :--- | :--- | ---: |
| [GEMM SYRK](results/benchmarks/gemm_syrk-npu.jsonl) | 513×512 | BF16 | **21.07 μs** |
| [Muon Gram-NS](results/benchmarks/muon_gram_ns-npu.jsonl) | 128×64 | BF16 | **55.80 μs** |
| [Engram mHC](results/benchmarks/engram_mhc-npu.jsonl) | 1024×4×3584 · K=3840 | BF16 | **406.25 μs** |
| [Engram mHC Backward](results/benchmarks/engram_mhc_backward-npu.jsonl) | 256×4×256 · K=256 | BF16 | **62.89 μs** |
| [Grouped Matmul + GeLU + MXFP8](results/benchmarks/grouped_matmul_activation_quant-npu.jsonl) | 256×256 · N=256 · E=2 | MXFP8 | **68.03 μs** |

固定输入通过数值检查后预热 20 次，再测 10 批，每批 50 次。点击算子名查看原始样本和误差。这些用例仅报告绝对延迟。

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

[所有接口与验证状态](docs/operators/README.md)　·　[测试与性能分析](docs/benchmarking.md)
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

GPU 使用 CUDA C++、Triton 和 TileLang。NPU 需先配好 torch_npu 并手动加载 CANN，DeepJIT 在首次调用时编译 Ascend C 内核。[环境与版本要求](docs/getting-started.md)

```python
import torch
from xpu_kernels import rms_norm

x = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
weight = torch.ones(x.size(-1), device=x.device, dtype=x.dtype)
y = rms_norm(x, weight)
```

## 许可证

[Apache-2.0](LICENSE)　·　[第三方源码及许可范围](THIRD_PARTY_NOTICES.md)
