# 安装与设备验证记录

## 实验目的

汇总 RMSNorm 主线接入验收结果，以及 GPU 0.3.0 与 NPU 0.2.0 两个历史版本的源码测试、wheel 独立安装运行与性能数据覆盖范围。

## 实验条件

两端均在项目私有环境中运行，构建缓存与输出保存在项目目录内。GPU 为 NVIDIA L20X（CC 9.0）、PyTorch 2.13.0+cu126、CUDA runtime 12.6、NVCC 12.8、Triton 3.7.1、TileLang 0.1.15。NPU 为 Ascend950DT_9582、PyTorch 2.9.0+cpu、torch_npu 2.9.0.post7.dev20260817、CANN 9.2.0 B096。

wheel 验证从独立安装目录导入，通过 `XPU_KERNELS_CACHE_DIR` 指向项目缓存目录完成设备编译运行，并核对 TileKernels（MIT 许可）、CUDA 与 Ascend 源码、DeepJIT 头文件及其许可证。

## 实验结果

### 当前 RMSNorm 主线接入验证

主机扩展编译通过，两种目标尺寸的内核均在设备上完成编译。精度标准 2.1 全部通过，共 42 组输入（12 组优化路径、30 组 CANN 主线路径，共 84 个 `y` 与 `rstd` 输出），分别对照 FP64 参考值以及已保存的同输入 L20X 实跑结果。

公开 `out` 复用与非默认 stream 已实际运行通过。wheel 构建、资源检查、独立目录加载和设备运行通过，wheel 内两种优化方案均重新编译运行，RMSNorm 测试 6 项通过、2 项 GPU 专用测试跳过。

本次记录中，GPU 连接中断，新版源码未完成设备复验。部分流水记录导出时丢失，两份大尺寸输入的计数器采集耗时异常。

### 历史设备与 wheel 验证

| 验证项 | GPU L20X | NPU 950DT |
|---|---|---|
| 版本 | 0.3.0 | 0.2.0 设备记录 |
| 源码测试 | 46 项通过，5 项跳过 | 40 项通过，9 项跳过 |
| 跳过内容 | NPU 专用测试等当前后端不适用项 | GPU、Triton 专用测试等当前后端不适用项 |
| wheel 构建与独立安装 | 通过 | 通过 |
| wheel 内设备源码运行 | RMSNorm，FP32 / FP16 / BF16；mHC，BF16 | RMSNorm，FP32 / FP16 / BF16；mHC，FP16 / BF16 |
| mHC 优化路径 | TileKernels，2×1024×4×6144，四个输出通过 | 本库优化实现，2×1024×4×6144，四个输出通过 |
| 非默认 stream 与输出复用 | RMSNorm、mHC 通过 | RMSNorm、mHC 通过 |

GPU 侧 mHC wheel 测试执行 6 项（4 项通过、2 项 NPU 专用跳过），全量输出检查覆盖 `512×4×2560`、`513×4×2688` 和 `2×256×4×6144`，独立 FP64 golden 另与 PyTorch autograd 核对。

### 性能记录覆盖范围

当前 [RMSNorm 实测结果](operators/rms_norm/optimization.md#实测结果) 展示的是 Ascend 950DT 的 msprof 内核耗时对照（`2048×20480` 与 `4096×20480`）。Event 测量属于旧数据，涵盖 GPU BF16 48 个 shape × 4 种实现共 192 项、NPU 48 个 shape × 3 种精度 × 2 种实现共 288 项（逐调用分配输出），以及单独保存的预分配输出历史表 [rmsnorm-preallocated.md](performance/rmsnorm-preallocated.md)。

mHC 覆盖 GPU 与 NPU 相同的 16 个 BF16 shape。Event 记录含 GPU TileKernels 16 项、NPU 原生与优化 32 项，每项以 CPU FP64 公式检查边界与内部 token。官方 profiler 含 NPU msprof 原生与优化各 400 次目标 launch、GPU Nsight Compute 400 次 launch，每组剔除 20 次预热后保留 5 次正式采样。

## 数据来源

- 当前 RMSNorm msprof 对照见 [RMSNorm 实测结果](operators/rms_norm/optimization.md#实测结果)，完整公开记录索引见 [results/benchmarks/README.md](../results/benchmarks/README.md)。
- 私有日志与退出码保存在 `runs/mhc-gpu-accept/`、`runs/mhc-gpu-profile/`、`runs/mhc-gpu-release/`、`runs/mhc-gpu-030-final/`、`runs/mhc-npu-final/`、`runs/mhc-mainline-accept/`、`runs/mhc-mainline-profiler/` 和 `runs/rms-native-comparison/`。

### 复核表格与图形

```bash
PYTHONPATH=src python tools/render_native_comparisons.py --check
PYTHONPATH=src python tools/render_homepage_performance.py --check
PYTHONPATH=src python tools/render_homepage_charts.py --check
PYTHONPATH=src python tools/render_rmsnorm_table.py --check
```
