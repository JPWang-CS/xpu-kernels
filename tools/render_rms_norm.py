"""Render the CANN-contract RMSNorm table from msprof kernel samples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def measurements():
    from homepage_catalog import select_best
    path = ROOT / "results/benchmarks/rms_norm-msprof.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 4 or any(len(r["samples_us"]) != 20 or r["warmup_iterations"] != 20 for r in rows):
        raise ValueError("Expected two paired shapes with 20 kernel samples per implementation")
    results = []
    for m in (2048, 4096):
        entry = dict(api="rms_norm", dtype="bfloat16", shape=[m, 20480], candidates=["optimized"])
        result = select_best(entry, rows)
        if result["winner"] != "optimized":
            raise ValueError("RMSNorm chart expects an optimized winner")
        results.append({"shape": entry["shape"], "latency_us": result["latency_us"]})
    return results


def render():
    cases = measurements()
    text = """# RMSNorm：CANN 主线与优化

**Ascend950DT_9582 · BF16 · μs/次**。原生实现调用测试时 CANN 包中的 `torch_npu.npu_rms_norm`，优化实现通过本库公开的 `rms_norm` 入口调用。

| Shape | 原生 | 优化 | 加速比 |
|---|---:|---:|---:|
"""
    for case in cases:
        native, optimized = case["latency_us"]
        text += f"| {case['shape'][0]} × 20480 | {native:.2f} | {optimized:.2f} | {native/optimized:.2f}× |\n"
    text += """
## 测量条件

原生与优化实现使用同一份输入，分别对照参考输出。各预热 20 次，随后取 20 次 msprof `Task Duration(us)` 的中位数。采集到的内核分别为 `RmsNorm` 和 `rms_norm`。

## 数值与适用范围

公式为 `rstd = 1/sqrt(mean(X²)+eps)`、`Y = cast(X*rstd*gamma)`，最后转换到输入精度。42 组输入共 84 项输出检查通过精度标准 2.1；其中 12 组执行目标优化，30 组执行主线。FP64 参考值由精确 BF16 输入重新计算，GPU 标杆来自已保存的同输入 NVIDIA L20X 实跑结果。

`M=2048` 使用两个 X 行槽与整行 Y；`M=4096` 使用三个 X 行槽与两段 Y。其他输入由 CANN 主线处理。完整接口见 [RMSNorm](../operators/rms_norm.md)。

## 复现

```bash
python -m xpu_kernels.profile_matrix --operator rms_norm --output runs/profile/rms_norm
```

[内核样本](../../results/benchmarks/rms_norm-msprof.jsonl) · [精度检查结果](data/rmsnorm-cann-precision21.json) · [测量方法](../benchmarking.md)
"""
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    from doc_sections import measured_body, update_measured_section
    relative = "docs/operators/rms_norm/optimization.md"
    target = ROOT / relative
    expected = update_measured_section(target, measured_body(render(), "docs/performance/rms_norm.md", relative))
    if args.check:
        if target.read_text(encoding="utf-8") != expected:
            raise SystemExit("RMSNorm CANN table is stale")
    else:
        target.write_text(expected, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
