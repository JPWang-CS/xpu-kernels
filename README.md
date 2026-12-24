<div align="center">
<a id="top"></a>

<p><img src="docs/assets/xpu-kernels-banner.png" width="100%" alt="xpu-kernels · GPU / NPU Kernel Library"></p>

**面向大模型训练与推理的 PyTorch 算子库**

<a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3479B9?logo=python&amp;logoColor=FFD64A&amp;style=for-the-badge&amp;labelColor=101E35" alt="Python 3.10+"></a>
<a href="src/xpu_kernels"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&amp;logoColor=white&amp;style=for-the-badge&amp;labelColor=101E35" alt="PyTorch"></a>
<a href="docs/getting-started.md#昇腾-npu"><img src="https://img.shields.io/badge/Ascend-NPU-087E99?logo=huawei&amp;logoColor=FF5252&amp;style=for-the-badge&amp;labelColor=101E35" alt="Ascend NPU"></a>
<a href="docs/getting-started.md#nvidia-gpu"><img src="https://img.shields.io/badge/NVIDIA-GPU-548600?logo=nvidia&amp;logoColor=8BCE00&amp;style=for-the-badge&amp;labelColor=101E35" alt="NVIDIA GPU"></a>
<a href="docs/repository-layout.md"><img src="https://img.shields.io/badge/DeepJIT-7253CD?style=for-the-badge" alt="DeepJIT"></a>

<kbd> <a href="#benchmarks"><b>⚡ 性能实测</b></a> </kbd>　<kbd> <a href="#operators"><b>🧩 算子目录</b></a> </kbd>　<kbd> <a href="#quick-start"><b>🚀 快速上手</b></a> </kbd>　<kbd> <a href="docs/operators/README.md"><b>📚 API 文档</b></a> </kbd>　<kbd> <a href="#inside"><b>🔬 内核拆解</b></a> </kbd>

</div>

<!-- BEGIN homepage-performance -->
<a id="benchmarks"></a>

<div align="center">

**10 个算子**　 ·　**41 组 Ascend 950DT 实测**　 ·　**16 组 NVIDIA L20X 实测**

</div>

[![Ascend 950DT 典型输入的基线耗时与加速比，按基线耗时从低到高轮播](docs/assets/benchmark-speedups.gif)](https://jpwang-cs.github.io/xpu-kernels/)

<div align="center">

<kbd> <a href="https://jpwang-cs.github.io/xpu-kernels/"><b>🧭 打开交互图 · 选择算子和输入尺寸 ↗</b></a> </kbd>

</div>

<details>
<summary>查看 RMSNorm 与 mHC Post Backward 耗时对比</summary>

![Ascend 950DT · RMSNorm 和 mHC Post Backward 与 CANN 原生内核对照](docs/assets/benchmark-featured.png)

</details>

<a id="operators"></a>

## ⚡ Ascend 950DT 性能实测

展开算子名查看接口和耗时变化，点击加速比查看优化方案，点击 ↗ 在图中定位。

### 🔹 对比 CANN 原生算子

| 算子 | 加速比 | 典型输入 | 基线 → 本库 (μs) |
| :--- | ---: | :--- | ---: |
| <details><summary>RMSNorm</summary>RMS 归一化 · `optimized` · 对照 CANN<br>2 组输入 · 单次节省 31.62 μs<br><a href="docs/operators/rms_norm/README.md">接口与示例</a></details> | [**1.62×**](docs/operators/rms_norm/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#rms_norm) | BF16 · 2048×20480 | 82.89 → 51.27 |
| <details><summary>mHC Post Backward</summary>mHC 四路梯度 · `optimized` · 对照 CANN<br>16 组输入 · 单次节省 206.25 μs<br><a href="docs/operators/mhc_post_backward/README.md">接口与示例</a></details> | [**3.31×**](docs/operators/mhc_post_backward/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#mhc_post_backward) | BF16 · 2048×4×6144 | 295.69 → 89.44 |
| <details><summary>GEMM SYRK</summary>对称自乘与残差融合 · `optimized` · 对照 CANN 矩阵乘<br>11 组输入 · 单次节省 1637.81 μs<br><a href="docs/operators/gemm_syrk/README.md">接口与示例</a></details> | [**1.85×**](docs/operators/gemm_syrk/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#gemm_syrk) | BF16 · 5×4608×7168 | 3556.11 → 1918.30 |
| <details><summary>Grouped MM + GeLU + MXFP8</summary>分组矩阵乘、GeLU 与 MX 量化 · `optimized` · 对照 CANN<br>2 组输入 · 单次节省 5.55 μs<br><a href="docs/operators/grouped_matmul_activation_quant/README.md">接口与示例</a></details> | [**1.04×**](docs/operators/grouped_matmul_activation_quant/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#grouped_matmul_activation_quant) | MXFP8 · 4096×3584 · N=3584 · E=2 | 146.04 → 140.49 |

### 🔸 对比单算子拼接

| 算子 | 加速比 | 典型输入 | 任务数 | 基线 → 本库 (μs) |
| :--- | ---: | :--- | :---: | ---: |
| <details><summary>Quant Payload</summary>量化与通信打包 · `optimized` · 对照 单算子拼接<br>1 组输入 · 单次节省 49.50 μs<br><a href="docs/operators/fused_quant_payload/README.md">接口与示例</a></details> | [**14.39×**](docs/operators/fused_quant_payload/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#fused_quant_payload) | BF16 · 16×2560 | `25 → 1` | 53.19 → 3.70 |
| <details><summary>Send Slots</summary>专家结果槽位整理 · `optimized` · 对照 单算子拼接<br>1 组输入 · 单次节省 19.06 μs<br><a href="docs/operators/fused_send_slots/README.md">接口与示例</a></details> | [**6.51×**](docs/operators/fused_send_slots/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#fused_send_slots) | BF16 · 256×2560 | `10 → 1` | 22.52 → 3.46 |
| <details><summary>Owner Combine</summary>专家输出加权合并 · `optimized` · 对照 单算子拼接<br>1 组输入 · 单次节省 29.05 μs<br><a href="docs/operators/fused_owner_combine/README.md">接口与示例</a></details> | [**9.21×**](docs/operators/fused_owner_combine/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#fused_owner_combine) | BF16 · 2×16×8×2560 | `11 → 1` | 32.59 → 3.54 |
| <details><summary>Muon Gram-NS</summary>Muon 五轮正交化 · `optimized` · 对照 单算子拼接<br>3 组输入 · 单次节省 1398.99 μs<br><a href="docs/operators/muon_gram_ns/README.md">接口与示例</a></details> | [**1.99×**](docs/operators/muon_gram_ns/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#muon_gram_ns) | BF16 · 2304×7168 | `46 → 3` | 2814.36 → 1415.37 |
| <details><summary>Engram mHC</summary>Engram 四路残差融合 · `optimized` · 对照 单算子拼接<br>3 组输入 · 单次节省 3308.06 μs<br><a href="docs/operators/engram_mhc/README.md">接口与示例</a></details> | [**3.18×**](docs/operators/engram_mhc/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#engram_mhc) | BF16 · 4096×4×3584 | `40 → 1` | 4823.06 → 1515.00 |
| <details><summary>Engram mHC Backward</summary>Engram 四路残差反向 · `optimized` · 对照 单算子拼接<br>1 组输入 · 单次节省 2311.67 μs<br><a href="docs/operators/engram_mhc_backward/README.md">接口与示例</a></details> | [**4.54×**](docs/operators/engram_mhc_backward/optimization.md) [↗](https://jpwang-cs.github.io/xpu-kernels/#engram_mhc_backward) | BF16 · 1024×4×3584 | `101 → 1` | 2965.11 → 653.44 |

🧮 **GEMM SYRK**　11 组模型尺寸相对 `torch.matmul` 加速 **1.72×–1.89×**。

⚠️ **慢于基线**　Grouped MM + GeLU + MXFP8 `4096×7168 · N=4608 · E=2` 为 **0.91×**。

> 任务数按「拼接 → 融合」列出。msprof 取每次调用的内核总耗时中位数。加速比 = 基线 ÷ 本库。

<div align="center">

[📊 **全部 41 组输入与 GPU 数据**](docs/performance/kernel-matrix.md)　 ·　 [🧪 **复现实验**](docs/benchmarking.md#同卡配对测量)　 ·　 [🔎 **对照代码**](src/xpu_kernels/_profile_baselines.py)

</div>
<!-- END homepage-performance -->

<a id="quick-start"></a>

## 🚀 快速上手

```bash
git clone --recurse-submodules https://github.com/JPWang-CS/xpu-kernels.git
cd xpu-kernels
```

<details>
<summary>🔴 <b>Ascend NPU</b>　·　DeepJIT + Ascend C</summary>

安装匹配的 PyTorch 和 torch_npu，手动加载 CANN，然后执行以下命令。

```bash
python -m pip install -e .
xpu-kernels build --backend npu
```

</details>

<details>
<summary>🟢 <b>NVIDIA GPU</b>　·　CUDA C++ / Triton / TileLang</summary>

准备好 CUDA Toolkit 和支持 C++20 的编译器。GPU 支持 RMSNorm 和 mHC Post Backward。

```bash
python -m pip install -e '.[gpu]'
xpu-kernels build --backend gpu
```

</details>

### 在昇腾上运行 RMSNorm

```python
import torch
import torch_npu
from xpu_kernels import rms_norm

x = torch.randn(2048, 20480, device="npu", dtype=torch.bfloat16)
weight = x.new_ones((x.size(-1),))
y = rms_norm(x, weight)
```

[环境与版本](docs/getting-started.md)　·　[GPU 用例](docs/getting-started.md#nvidia-gpu)　·　[添加新算子](docs/repository-layout.md)

<a id="inside"></a>

## 🔬 内核拆解

<table>
<tr>
<td width="33%" valign="top">

**🧊 RMSNorm**

一行数据如何留在片上，省掉第二次读取？

[看整行复用 →](docs/operators/rms_norm/optimization.md)

</td>
<td width="33%" valign="top">

**🌀 mHC Backward**

四路梯度如何共享输入，减少重复搬运？

[看反向数据流 →](docs/operators/mhc_post_backward/optimization.md)

</td>
<td width="33%" valign="top">

**📦 MoE**

一次专家路由如何完成打包、分发与合并？

[看三个融合内核 →](docs/operators/fused_quant_payload/optimization.md)

</td>
</tr>
</table>

<div align="center">

[源代码](src/xpu_kernels)　 ·　 [报告问题](https://github.com/JPWang-CS/xpu-kernels/issues)　 ·　 [Apache-2.0](LICENSE)　 ·　 [第三方许可](THIRD_PARTY_NOTICES.md)　 ·　 [↑ 回到顶部](#top)

</div>
