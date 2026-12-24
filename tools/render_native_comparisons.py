"""Render native/final comparisons from device-validated public measurements."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from homepage_catalog import PAGES_URL

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
BEGIN = "<!-- BEGIN homepage-performance -->"
END = "<!-- END homepage-performance -->"
REPO_URL = "https://github.com/JPWang-CS/xpu-kernels"



def load(name, method, operator):
    index = {}
    for line in (ROOT / "results/benchmarks" / name).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["operator"] != operator or row["correctness"]["status"] != "PASS" or row["measurement_method"] != method:
            raise ValueError(f"invalid evidence in {name}")
        key = (tuple(row["shape"]), row["dtype"], row["implementation"])
        if key in index:
            raise ValueError(f"duplicate evidence in {name}: {key}")
        value = row.get("latency_us_median", row.get("latency_ms_median", 0)*1000)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("invalid latency")
        index[key] = row
    return index


def table(index, shapes, dtype, optimized="optimized"):
    lines = ["| Shape | 原生 | 优化 |", "|---|---:|---:|"]
    for shape in shapes:
        rows = [index[(tuple(shape), dtype, impl)] for impl in ("native", optimized)]
        if any(rows[0][key] != rows[1][key] for key in ("hardware", "torch", "runtime", "measurement_method")):
            raise ValueError("native and optimized measurement conditions differ")
        values = [row.get("latency_us_median", row.get("latency_ms_median", 0)*1000) for row in rows]
        cells = [f"**{t:.3f}**" if t == min(values) else f"{t:.3f}" for t in values]
        lines.append("| " + " × ".join(map(str, shape)) + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def mhc_records():
    records = load("mhc-post-backward-msprof.jsonl", "msprof Task Duration(us)", "mhc_post_backward")
    from xpu_kernels.mhc_post_backward_workload import SHAPES
    if set(records) != {(s, "bfloat16", impl) for s in SHAPES for impl in ("native", "optimized")}:
        raise ValueError("incomplete mHC matrix")
    for shape, _, _ in records:
        t = shape[0] if len(shape) == 3 else shape[0]*shape[1]
        if not (2048 <= t <= 49152 and shape[-2] == 4 and shape[-1] in (2560,5120,6144,7168)):
            raise ValueError("public mHC shape is outside the optimized range")
    return records, SHAPES


def rms_records():
    from xpu_kernels.bench import validate_benchmark_record
    from xpu_kernels.suites import RMSNORM_SHAPES
    records = load("rmsnorm-npu-mainline.jsonl", "torch.npu.Event.elapsed_time", "rms_norm")
    if set(records) != {(s, dtype, impl) for s in RMSNORM_SHAPES
                           for dtype in ("float32","float16","bfloat16") for impl in ("native","ascendc")}:
        raise ValueError("incomplete native RMSNorm matrix")
    for row in records.values():
        validate_benchmark_record(row)
        if (row["warmup_iterations"], row["batches"], row["iterations_per_batch"]) != (20,10,50):
            raise ValueError("inconsistent RMSNorm settings")
    return records, RMSNORM_SHAPES


def homepage(snapshot=None):
    from homepage_catalog import catalog, overview, render_catalog
    entries, exports = snapshot if snapshot is not None else catalog()
    render_catalog(entries, exports)
    measured = [e for e in entries if "result" in e or "absolute_us" in e]
    total = sum(len(e.get("matrix", [])) for e in measured)
    gpu = sum(len(e.get("gpu", {})) for e in measured)
    sections = ['<a id="benchmarks"></a>']
    if total:
        sections.append('<div align="center">\n\n'
                        f'**{len(measured)} 个算子**　 ·　**{total} 组 Ascend 950DT 实测**　 ·　'
                        f'**{gpu} 组 NVIDIA L20X 实测**\n\n</div>')
    if any("result" in e for e in measured):
        sections.append(
            "[![Ascend 950DT 典型输入的基线耗时与加速比，按基线耗时从低到高轮播]"
            f"(docs/assets/benchmark-speedups.gif)]({PAGES_URL})"
        )
        sections.append(
            '<div align="center">\n\n'
            f'<kbd> <a href="{PAGES_URL}"><b>🧭 打开交互图 · 选择算子和输入尺寸 ↗</b></a> </kbd>'
            '\n\n</div>'
        )
    if any(e.get("featured") for e in measured):
        sections.append("<details>\n<summary>查看 RMSNorm 与 mHC Post Backward 耗时对比</summary>\n\n"
                        "![Ascend 950DT · RMSNorm 和 mHC Post Backward 与 CANN 原生内核对照](docs/assets/benchmark-featured.png)\n\n</details>")
    sections.extend(['<a id="operators"></a>', "## ⚡ Ascend 950DT 性能实测"])
    if measured:
        if any("result" in e for e in measured):
            sections.append("展开算子名查看接口和耗时变化，点击加速比查看优化方案，点击 ↗ 在图中定位。")
        sections.append(overview(measured, [e["api"] for e in measured]))
    if total:
        for item in measured:
            if item.get("model") and item["api"] == "gemm_syrk":
                ratios = [base / us for _, base, us in item["matrix"]]
                sections.append(f"🧮 **GEMM SYRK**　{len(ratios)} 组模型尺寸相对 `torch.matmul` "
                                f"加速 **{min(ratios):.2f}×–{max(ratios):.2f}×**。")
        slower = [(e["title"], dims, base / us) for e in measured
                  for dims, base, us in e.get("matrix", []) if base and us > base]
        if slower:
            detail = "、".join(f"{name} `{dims}` 为 **{ratio:.2f}×**" for name, dims, ratio in slower[:3])
            sections.append(f"⚠️ **慢于基线**　{detail}。" if len(slower) <= 3 else
                            f"⚠️ **{len(slower)} 组输入慢于基线**　{detail}。")
        sections.append("> 任务数按「拼接 → 融合」列出。msprof 取每次调用的内核总耗时中位数。加速比 = 基线 ÷ 本库。")
        sections.append('<div align="center">\n\n'
                        f'[📊 **全部 {total} 组输入与 GPU 数据**](docs/performance/kernel-matrix.md)'
                        '　 ·　 [🧪 **复现实验**](docs/benchmarking.md#同卡配对测量)'
                        '　 ·　 [🔎 **对照代码**](src/xpu_kernels/_profile_baselines.py)\n\n</div>')
    return "\n\n".join(sections)


def kernel_matrix(entries):
    lines = ["# 设备内核实测", "",
             "Ascend 950DT 使用 msprof，NVIDIA L20X 使用 Nsight Compute。表中耗时单位为 μs。"
             "加速比仅比较同一台 950DT 上的基线与 XPU 实现。小于 1 表示当前实现更慢。",
             "", "[采集与校验](../benchmarking.md#同卡配对测量) · [算子索引](../operators/README.md)"]
    for item in entries:
        if not item.get("matrix"):
            continue
        gpu = item.get("gpu")
        dtype = item.get("scope", "BF16")
        lines.extend(["", f"## [{item['title']}](../operators/{item['api']}/optimization.md) · {dtype}", "",
                      f"[950DT 样本](../../results/benchmarks/{item['source']})" +
                      (f" · [L20X 样本](../../results/benchmarks/{item['gpu_source']})" if gpu else ""), "",
                      f"| 输入 | 950DT {item.get('baseline_label', 'CANN')} | 950DT XPU | 加速比 |"
                      + (" L20X TileLang |" if gpu else ""),
                      "| :--- | ---: | ---: | ---: |" + (" ---: |" if gpu else "")])
        for dims, baseline, us in item["matrix"]:
            line = (f"| {dims} | {baseline:.2f} | {us:.2f} | {baseline/us:.2f}× |"
                    if baseline else f"| {dims} | — | {us:.2f} | — |")
            lines.append(line + (f" {gpu[dims]:.2f} |" if gpu else ""))
    return "\n".join(lines) + "\n"


def legacy_documents():
    rms, shapes = rms_records()
    rtext = r"""# RMSNorm 历史 NPU 原生与旧实现对照

## 实验目的

在 Ascend 950DT 上比较 CANN 原生 `torch_npu.npu_rms_norm` 与旧版 Ascend C 实现的 Eager 调用耗时。两种实现都在每次调用时分配输出，测试覆盖 48 种输入尺寸和 BF16、FP16、FP32 三种精度。

## 实验条件

- 设备与软件环境为 Ascend950DT_9582、PyTorch 2.9.0+cpu、torch_npu 2.9.0.post7.dev20260817、CANN 9.2.0 B096。
- 计时方式为设备 Event（Eager 模式），预热 20 次，测量 10 批 × 50 次，取各批单次平均时间的中位数，单位 μs/次，区间包含 CPU 提交间隙。
- 两边每次调用均分配输出。原生接口同时返回归一化结果和 `rstd`，本库接口返回归一化结果。
- 数值顺序上，该历史实现遵循先将 FP32 归一化值转回输入精度再乘权重，CANN 原生在融合计算最后转回输出精度，两者分别与对应独立公式比对。

## 实验结果

各行加粗数值表示该行较低耗时。
"""
    for dtype, title in (("bfloat16","BF16"),("float16","FP16"),("float32","FP32")):
        rtext += f"\n### {title}\n\n" + table(rms,shapes,dtype,"ascendc") + "\n"
    rtext += r"""
## 数据来源

- [288 项原始记录](../../results/benchmarks/rmsnorm-npu-mainline.jsonl)，保存误差、每批样本、软件版本与输出分配方式。
- GPU 各实现相同数值顺序对照见 [性能与实验记录索引](README.md)。

用当前实现重新测量时，将结果另存到新文件。

```bash
python -m xpu_kernels.cli bench --device npu --native-reference \
  --warmup 20 --batches 10 --iterations-per-batch 50 \
  --output results/benchmarks/rmsnorm-npu-current.jsonl
```
"""
    return {ROOT / "docs/performance/rmsnorm-native.md": rtext}


def latency(row):
    return row.get("latency_us_median",row.get("latency_ms_median",0)*1000)


def combined_table(shapes, columns):
    lines=["| Shape | "+" | ".join(label for label,_ in columns)+" |",
           "|---|"+"---:|"*len(columns)]
    for shape in shapes:
        values=[latency(index[(tuple(shape),"bfloat16",impl)]) for _,(index,impl) in columns]
        lines.append("| "+" × ".join(map(str,shape))+" | "+" | ".join(f"{v:.3f}" for v in values)+" |")
    return "\n".join(lines)


def documents():
    files=legacy_documents()
    mhc,shapes=mhc_records()
    gpu=load("mhc-post-backward-gpu-ncu.jsonl","Nsight Compute gpu__time_duration.sum","mhc_post_backward")
    if set(gpu)!={(s,"bfloat16","tilelang") for s in shapes}:
        raise ValueError("incomplete GPU mHC matrix")
    files[ROOT/"docs/performance/mhc_post_backward.md"]=r"""# mHC Post Backward 性能

## Ascend 950DT 与 NVIDIA L20X · BF16

NPU 对比 CANN `aclnnMhcPostBackward` 与本库内核。GPU 列为 NVIDIA L20X 上 DeepSeek TileKernels 的 TileLang 实现。耗时单位为 μs。

每组预热 20 次，取后续 5 次内核耗时的中位数。msprof 读取 `MIX_AIC` 的 `Task Duration(us)`，Nsight Compute 读取 `gpu__time_duration.sum` 并将 ns 换算成 μs。连续调用复用缓冲区。NCU 使用 kernel replay，cache-control 和 clock-control 均为 none。

"""+combined_table(shapes,[("NPU 950DT（原生）",(mhc,"native")),("NPU 950DT（优化）",(mhc,"optimized")),("GPU L20X（TileLang）",(gpu,"tilelang"))])+r"""

三维输入为 `T×4×D`，四维输入为 `B×S×4×D`，其中 `T = B×S`。NPU 两种实现共用输入。GPU 按相同分布独立生成输入。

## 运行环境

| 项目 | NPU | GPU |
|---|---|---|
| 设备 | Ascend950DT_9582 | NVIDIA L20X，CC 9.0 |
| PyTorch | 2.9.0+cpu | 2.13.0+cu126 |
| 运行环境 | torch_npu 2.9.0.post7.dev20260817，CANN 9.2.0 B096 | CUDA runtime 12.6，NVCC 12.8，TileLang 0.1.15 |
| 原始内核样本 | 原生 400 条、优化 400 条 | TileLang 400 条 |

## 复现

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

## 数据来源

- [NPU 内核统计](../../results/benchmarks/mhc-post-backward-msprof.jsonl) · [原生样本](data/mhc-mainline-native.csv) · [优化样本](data/mhc-mainline-optimized.csv)
- [GPU 内核统计](../../results/benchmarks/mhc-post-backward-gpu-ncu.jsonl) · [NCU 样本](data/mhc-gpu-tilelang.csv)
- Event 调用记录见 [NPU](../../results/benchmarks/mhc-post-backward-npu-mainline.jsonl) · [GPU](../../results/benchmarks/mhc-post-backward-gpu-tilelang.jsonl)
- [算子公式、适用范围与调用示例](../operators/mhc_post_backward.md)
"""
    rms,rshapes=rms_records()
    rgpu=load("rmsnorm-gpu-mainline.jsonl","torch.cuda.Event.elapsed_time","rms_norm")
    from xpu_kernels.bench import validate_benchmark_record
    expected={(s,"bfloat16",impl) for s in rshapes for impl in ("cuda","triton","torch","native")}
    if set(rgpu)!=expected:raise ValueError("incomplete matched GPU RMSNorm matrix")
    for row in rgpu.values():
        validate_benchmark_record(row)
        if row['schema_version']!=4 or 'per_call' not in row['output_allocation']['strategy']:
            raise ValueError("RMSNorm comparison requires per-call allocation")
    files[ROOT/"docs/performance/README.md"]=r"""# 性能与实验记录索引

## 主题导航

- [内核实测](kernel-matrix.md) 汇总 Ascend 950DT 上的 10 个算子，并列出 mHC Post Backward 在 NVIDIA L20X 上的实测结果。
- 当前主线算子优化与对照见 [RMSNorm 优化方案](../operators/rms_norm/optimization.md#实测结果) 与 [mHC Post Backward 优化方案](../operators/mhc_post_backward/optimization.md#实测结果)。
- 历史 RMSNorm NPU 三精度对照（逐调用分配输出）见 [rmsnorm-native.md](rmsnorm-native.md)。
- 历史 RMSNorm 预分配输出与旧版 profiler 记录见 [rmsnorm-preallocated.md](rmsnorm-preallocated.md)。
- 设备安装、wheel 打包与跨版本验收记录见 [validation.md](../validation.md)。
- 基准采集口径、配对测量与复现命令见 [benchmarking.md](../benchmarking.md)。

---

## 实验目的

比较 RMSNorm 在 Ascend 950DT 和 NVIDIA L20X 上处理 48 种 BF16 输入的调用耗时。实验沿用旧版 RMSNorm 的舍入顺序。

## 实验条件

- 计时方式采用设备 Event 记录 Eager 模式下的当前设备流调用区间，可能包含 CPU 提交间隙。
- 每组预热 20 次，测量 10 批、每批 50 次，取各批单次平均耗时的中位数，单位为 μs/次。
- 各实现每次调用均分配输出缓冲区，原生 NPU 额外返回 `rstd`，本库接口返回归一化结果。
- 数值顺序上，历史旧库实现与 GPU 单算子拼接先将 FP32 归一化值转回输入精度再乘权重，CANN 与 PyTorch 原生实现在融合计算最后转换输出精度，各自按对应公式校验。当前仓库代码已统一为主线顺序，本表保留原始历史约定。
- NPU 环境为 Ascend950DT_9582、PyTorch 2.9.0+cpu、torch_npu 2.9.0.post7.dev20260817、CANN 9.2.0 B096。
- GPU 环境为 NVIDIA L20X（CC 9.0）、PyTorch 2.13.0+cu126、CUDA runtime 12.6、NVCC 12.8、Triton 3.7.1。

## 实验结果

**BF16 · μs/次 · 48 个 shape**。

"""+combined_table(rshapes,[("NPU 950DT（原生）",(rms,"native")),("NPU 950DT（旧实现）",(rms,"ascendc")),("GPU L20X",(rgpu,"cuda")),("GPU L20X（Triton）",(rgpu,"triton")),("GPU L20X（单算子拼接）",(rgpu,"torch")),("GPU L20X（原生）",(rgpu,"native"))])+r"""

## 数据来源

- [GPU 原始数据](../../results/benchmarks/rmsnorm-gpu-mainline.jsonl)，包含 48 个 shape × 4 种实现的 BF16 样本。
- [NPU 原始数据](../../results/benchmarks/rmsnorm-npu-mainline.jsonl)，包含 48 个 shape × 2 种实现 × 3 种精度样本。
- [RMSNorm 接口与公式](../operators/rms_norm/README.md) 与 [采集方法](../benchmarking.md)。

按当前代码重测可使用以下命令。

```bash
python -m xpu_kernels.cli bench --device cuda --native-reference --dtypes bfloat16 \
  --warmup 20 --batches 10 --iterations-per-batch 50 \
  --output results/benchmarks/rmsnorm-gpu-current.jsonl
python -m xpu_kernels.cli bench --device npu --native-reference \
  --warmup 20 --batches 10 --iterations-per-batch 50 \
  --output results/benchmarks/rmsnorm-npu-current.jsonl
```
"""
    from doc_sections import measured_body, relocate_links, update_measured_section
    previous = "docs/performance/mhc_post_backward.md"
    relative = "docs/operators/mhc_post_backward/optimization.md"
    body = files.pop(ROOT / previous)
    target = ROOT / relative
    for path in files:
        source = path.relative_to(ROOT).as_posix()
        files[path] = relocate_links(files[path], source, source)
    files[target] = update_measured_section(target, measured_body(body, previous, relative))
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for path, content in documents().items():
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"outdated table: {path.name}")
        else:
            path.write_text(content, encoding="utf-8")
    print("Native comparison tables match their recorded measurements")


if __name__ == "__main__":
    main()
