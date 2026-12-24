<div align="center">

# xpu-kernels

**面向训练与推理的 GPU / NPU 算子库**

PyTorch &nbsp; · &nbsp; NVIDIA CUDA &nbsp; · &nbsp; Ascend C &nbsp; · &nbsp; DeepJIT

[算子目录](#operators) &nbsp; / &nbsp; [性能实测](#benchmarks) &nbsp; / &nbsp; [快速上手](#quick-start) &nbsp; / &nbsp; [开发指南](docs/repository-layout.md)

</div>

<a id="operators"></a>

<!-- BEGIN homepage-performance -->
## 算子目录

点击接口查看输入约束和示例，点击功能查看内核设计。目标设备表示实现面向的平台。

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

<a id="benchmarks"></a>

## 性能实测

![典型输入下的原生与优化耗时](docs/assets/benchmark-featured.png)

| 算子 | 典型输入 | 设备与计时 | 原生 → 最优 (μs) | 加速比 |
| :--- | :--- | :--- | ---: | ---: |
| [RMSNorm](docs/operators/rms_norm/optimization.md) | 2048×20480 | 950DT · BF16 · Event | 83.16 → 48.53 | **1.71×** |
| [mHC Post Backward](docs/operators/mhc_post_backward/optimization.md) | 2048×4×6144 | 950DT · BF16 · Kernel | 295.69 → 89.44 | **3.31×** |

同一输入和计时条件下，按耗时中位数选择一个实现。Event 计整次调用，Kernel 计设备内核。[复现方法](docs/benchmarking.md) · [全部验证状态](docs/operators/README.md)
<!-- END homepage-performance -->

<a id="quick-start"></a>

## 快速上手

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

## License

公共代码采用 [Apache-2.0](LICENSE)。DeepSeek TileKernels GPU 源码保留随附的 [MIT License](src/xpu_kernels/backends/_tilekernels/LICENSE)。CANN 衍生的 NPU 内核保留 [CANN Open Software License 2.0](kernels/include/xpu_kernels/rms_norm/LICENSE)。NPU JIT 运行时使用 [DeepJIT](https://github.com/deepseek-ai/DeepJIT)。[第三方说明](THIRD_PARTY_NOTICES.md)
