"""Render RMSNorm performance tables from committed measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = (("npu", "ascendc", "NPU 950DT"), ("cuda", "cuda", "GPU L20X"),
           ("cuda", "triton", "GPU L20X（Triton）"), ("cuda", "torch", "GPU L20X（单算子拼接）"))
DTYPES = ("bfloat16", "float16", "float32")


def render() -> str:
    from xpu_kernels.bench import validate_benchmark_record
    from xpu_kernels.suites import RMSNORM_SHAPES

    index = {}
    for backend in ("gpu", "npu"):
        path = ROOT / "results/benchmarks" / f"rmsnorm-{backend}-v2.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            validate_benchmark_record(row)
            if row["correctness"]["status"] != "PASS":
                raise ValueError(f"unverified result: {path}")
            if (row["warmup_iterations"], row["batches"], row["iterations_per_batch"]) != (20, 10, 50):
                raise ValueError("inconsistent benchmark settings")
            key = (row["device"], row["implementation"], row["dtype"], tuple(row["shape"]))
            if key in index:
                raise ValueError(f"duplicate result: {key}")
            index[key] = row["latency_ms_median"] * 1000
    expected = {(device, impl, dtype, shape) for device, impl, _ in COLUMNS
                for dtype in DTYPES for shape in RMSNORM_SHAPES}
    if set(index) != expected:
        raise ValueError(f"incomplete matrix: missing={expected-set(index)}, extra={set(index)-expected}")
    profiler = json.loads((ROOT / "docs/performance/rmsnorm-v2-profiler.json").read_text(encoding="utf-8"))
    text = r"""# RMSNorm 历史预分配输出测量

## 实验目的

在输出和临时缓冲区已分配的条件下，比较 48 种输入尺寸、三种精度下的 RMSNorm 调用耗时。另用 NCU 和 msprof 采集 BF16 `128×4096` 的内核时间。

## 实验条件

- 对比实现包含 NPU 950DT 历史实现、GPU L20X 本库实现、GPU L20X Triton 实现以及 GPU L20X 单算子拼接（依次在 GPU 上执行平方、均值、加 `epsilon=1e-5`、倒数平方根、归一化和权重乘法）。
- 所有实现使用相同输入、权重与旧版舍入顺序（FP32 计算均方与归一化值，转回输入精度后再乘 `weight`），输出与临时缓冲区均预分配。
- 每项先对照独立 golden 通过校验，再预热 20 次，测量 10 批 × 50 次，取各批单次平均耗时的中位数，单位为 μs/次。
- 计时使用 CUDA 与 NPU Event 记录 Eager 模式下当前设备流的调用区间，包含等待 CPU 提交后续操作的时间。设备时钟未锁定，两台设备分别测量。

| 项目 | GPU | NPU |
|---|---|---|
| 完整型号 | NVIDIA L20X，CC 9.0 | Ascend950DT_9582 |
| Python | 3.12.3 | 3.11.18 |
| PyTorch | 2.13.0+cu126 | 2.9.0+cpu |
| 后端 | CUDA runtime 12.6，NVCC 12.8.61，Triton 3.7.1 | torch_npu 2.9.0.post7.dev20260817，CANN 9.2.0 B096 |
| C++ 编译器 | GCC 13.3 | GCC 13.4 |

## 实验结果

576 项正确性检查全部通过。在 BF16 `128 × 4096` 下，本库 GPU 实现为 7.011 μs，Triton 为 16.201 μs。在 `4096 × 8192` 下，Triton 为 37.066 μs，本库 GPU 实现为 58.522 μs。

### BF16

"""
    for dtype in DTYPES:
        if dtype != "bfloat16":
            text += f"\n<details>\n<summary>{'FP16' if dtype == 'float16' else 'FP32'}</summary>\n\n"
        text += "| Shape | " + " | ".join(c[2] for c in COLUMNS) + " |\n|---|---:|---:|---:|---:|\n"
        for shape in sorted(RMSNORM_SHAPES):
            values = [f"{index[device, impl, dtype, shape]:.3f}" for device, impl, _ in COLUMNS]
            text += f"| {shape[0]} × {shape[1]} | " + " | ".join(values) + " |\n"
        if dtype != "bfloat16":
            text += "\n</details>\n"
    text += rf"""
### 官方 profiler

独立采集 BF16 `128 × 4096`。Nsight Compute 使用 kernel replay 并保留设备时钟与缓存状态，用于单次 launch 诊断。msprof 排除前 5 次预热，统计随后 100 次任务的 `Task Duration` 中位数。

| 工具 | 设备 | 指标 | μs |
|---|---|---|---:|
| Nsight Compute | GPU L20X | 本库实现的一个 launch，Duration | {profiler['gpu']['duration_us']:.3f} |
| msprof | NPU 950DT | Task Duration 中位数 | {profiler['npu']['median_us']:.3f} |

## 数据来源

- 表格由 [GPU v2 记录](../../results/benchmarks/rmsnorm-gpu-v2.jsonl) 与 [NPU v2 记录](../../results/benchmarks/rmsnorm-npu-v2.jsonl) 生成，每条记录保存误差、10 批样本和软件版本。
- profiler 详细指标、采集参数与 NPU 样本见 [rmsnorm-v2-profiler.json](rmsnorm-v2-profiler.json)。
- 首版历史记录 [GPU v1](../../results/benchmarks/rmsnorm-gpu-v1.jsonl)（Triton）、[NPU v1](../../results/benchmarks/rmsnorm-npu-v1.jsonl) 与 [v1 profiler](rmsnorm-v1-profiler.json) 均原样保留。

复现与校验命令如下（NPU 需先手动 source 所选 CANN，将 `--device cuda` 换为 `--device npu`，profiler 使用 `--tool msprof --implementation ascendc`）。

```bash
python -m xpu_kernels.cli test --device cuda
python -m xpu_kernels.cli bench --device cuda --warmup 20 --batches 10 --iterations-per-batch 50
python -m xpu_kernels.cli profile --device cuda --tool ncu --implementation cuda --shape 128x4096 --dtype bfloat16 --output results/profiles/gpu-rmsnorm
python tools/render_rmsnorm_table.py
python tools/render_rmsnorm_table.py --check
```
"""
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "docs/performance/rmsnorm-preallocated.md"
    content = render()
    if args.check:
        if path.read_text(encoding="utf-8") != content:
            raise SystemExit("performance table differs from measurements")
        print("PASS: 576 measurements match the performance table")
    else:
        path.write_text(content, encoding="utf-8")
        print("Rendered 48 shapes x 3 dtypes x 4 implementations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
