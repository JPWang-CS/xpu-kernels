"""Update the README performance block from verified public device records."""
from pathlib import Path
import argparse
from homepage_catalog import catalog, render_catalog
from render_native_comparisons import BEGIN, END, homepage, kernel_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "README.md"
    original = path.read_text(encoding="utf-8")
    if original.count(BEGIN) != 1 or original.count(END) != 1:
        raise ValueError("README needs exactly one performance marker pair")
    start, stop = original.index(BEGIN)+len(BEGIN), original.index(END)
    if stop < start:
        raise ValueError("performance markers are reversed")
    entries, exports = catalog()
    updated = original[:start] + "\n" + homepage((entries, exports)) + "\n" + original[stop:]
    index = path.parent / "docs/operators/README.md"
    heading = "# 算子文档\n\n点击算子名查看接口与使用方法，点击功能了解优化设计、完整测量和适用范围。\n\n"
    contents = heading + render_catalog(entries, exports, prefix="") + "\n"
    updates = [(path, original, updated), (index, index.read_text(encoding="utf-8"), contents)]
    matrix = path.parent / "docs/performance/kernel-matrix.md"
    updates.append((matrix, matrix.read_text(encoding="utf8") if matrix.exists() else None, kernel_matrix(entries)))
    for item in entries:
        if "absolute_us" not in item and not item.get("comparison"):
            continue
        doc = index.parent / item["api"] / "optimization.md"
        old = doc.read_text(encoding="utf-8")
        begin, end = "<!-- BEGIN kernel-matrix -->", "<!-- END kernel-matrix -->"
        if old.count(begin) != 1 or old.count(end) != 1 or old.index(begin) >= old.index(end):
            raise ValueError(f"Missing kernel matrix markers in {doc}")
        lines = [begin, f"### Ascend 950DT · {item['scope']}", ""]
        if "result" in item:
            lines.extend([item["comparison"], "", f"| 输入规模 | {item['baseline_label']} (μs) | XPU (μs) | 加速比 |",
                          "| :--- | ---: | ---: | ---: |"])
            for shape, base, us in item["matrix"]:
                lines.append(f"| {shape} | {base:.2f} | {us:.2f} | {base/us:.2f}× |")
        else:
            lines.extend(["| 输入规模 | 内核耗时中位数 |", "| :--- | ---: |"])
            for shape, _, us in item["matrix"]:
                lines.append(f"| {shape} | {us:.2f} μs |")
        warmup, count = (4, 50) if item["api"] == "gemm_syrk" and item.get("model") else (20, 20)
        lines.extend(["", f"校验输出后预热 {warmup} 次。表中耗时为 msprof 记录的后续 {count} 次调用的内核耗时中位数。"])
        if item.get("model"):
            lines.extend(["", f"[早期对照数据](../../../results/benchmarks/{item['api']}-paired.jsonl)"])
        if item["api"] == "muon_gram_ns":
            lines.append("非方阵每次调用的耗时包括主内核和转置内核。")
        lines.extend(["", f"[逐次样本与精度](../../../results/benchmarks/{item['source']}) · "
                      "[复现方法](../../benchmarking.md#ascend-内核采集矩阵)", end])
        if "result" in item:
            anchor = "#模型尺寸" if item.get("model") else "#同卡配对测量"
            if item["api"] == "grouped_matmul_activation_quant":
                anchor = "#cann-分组矩阵乘激活量化"
            lines[-2] = lines[-2].replace("#ascend-内核采集矩阵", anchor)
        updates.append((doc, old, old.split(begin)[0] + "\n".join(lines) + old.split(end)[1]))
    for target, old, new in updates:
        if new == old:
            continue
        if args.check:
            raise SystemExit(f"outdated catalog: {target}")
        if (target.read_text(encoding="utf-8") if target.exists() else None) != old:
            raise RuntimeError(f"file changed during rendering: {target}")
        target.write_text(new, encoding="utf-8", newline="\n")
    print("README performance and operator index match the measured records")


if __name__ == "__main__":
    main()
