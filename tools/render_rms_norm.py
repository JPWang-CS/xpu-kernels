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

## Ascend 950DT · BF16

CANN 原生实现调用 `torch_npu.npu_rms_norm`，本库调用 `rms_norm`。两者共用输入，各预热 20 次，取后续 20 次 msprof `Task Duration(us)` 的中位数。对应内核为 `RmsNorm` 和 `rms_norm`，耗时单位为 μs。

| Shape | 原生 | 优化 | 加速比 |
|---|---:|---:|---:|
"""
    for case in cases:
        native, optimized = case["latency_us"]
        text += f"| {case['shape'][0]} × 20480 | {native:.2f} | {optimized:.2f} | {native/optimized:.2f}× |\n"
    text += """
## 复现

```bash
python -m xpu_kernels.profile_matrix --operator rms_norm --output runs/profile/rms_norm
```

[内核样本](../../results/benchmarks/rms_norm-msprof.jsonl) · [测量方法](../benchmarking.md)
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
