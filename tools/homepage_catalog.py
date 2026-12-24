from __future__ import annotations

import ast
from html import escape
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

_HEADER = (
    "| 算子 | 功能与方案 | 典型输入 | 设备与计时 | 耗时 (μs) | 加速比 / 状态 |",
    "| --- | --- | --- | --- | --- | --- |",
)


def _is_seq(val: Any) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


def _req_str(obj: Mapping[str, Any], key: str, ctx: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{ctx}: invalid {key}")
    return val.strip()


def _parse_shape(val: Any, ctx: str) -> tuple[int, ...]:
    if not _is_seq(val) or not val:
        raise ValueError(f"{ctx}: invalid shape")
    dims: list[int] = []
    for dim in val:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"{ctx}: invalid shape dim {dim!r}")
        dims.append(dim)
    return tuple(dims)


ROOT = Path(__file__).resolve().parents[1]
PAGES_URL = "https://jpwang-cs.github.io/xpu-kernels/"
METHODS = {"msprof Task Duration(us)": "Kernel"}
MATCH = ("inputs", "operator", "shape", "device", "hardware", "dtype", "measurement_method", "torch",
         "runtime", "warmup_iterations", "cache_policy", "clock_control", "measurement_scope",
         "numerical_contract", "execution_mode", "batches", "iterations_per_batch", "h_res")


def input_dtype(entry):
    dtype = entry.get("dtype", "")
    return entry.get("scope") or {"bfloat16": "BF16", "float16": "FP16", "float32": "FP32"}.get(dtype, dtype)


def select_best(entry, records):
    """Pool all repeats for each accepted implementation at one fixed workload."""
    api = entry["api"]
    shape = _parse_shape(entry["shape"], api)
    names = entry["candidates"]
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name.isidentifier() for name in names)
            or len(set(names)) != len(names) or "native" in names):
        raise ValueError(f"{api}: invalid candidates")
    baseline = entry.get("baseline", "native")
    if baseline not in {"native", "torch"} or baseline in names:
        raise ValueError(f"{api}: invalid baseline")
    groups = {impl: [] for impl in [baseline, *names]}
    contract = None
    for row in records:
        impl = row["implementation"]
        if tuple(row["shape"]) != shape or row["dtype"] != entry["dtype"]:
            continue
        if impl not in groups:
            if row["operator"] == api and row["correctness"]["status"] == "PASS":
                raise ValueError(f"{api}: measured implementation missing from candidates: {impl}")
            continue
        if row["operator"] != api or row["correctness"]["status"] != "PASS":
            raise ValueError(f"{api}: unverified or unrelated data")
        method = row["measurement_method"]
        if method not in METHODS or not row["hardware"]:
            raise ValueError(f"{api}: unsupported measurement")
        key = [row.get(k) for k in MATCH] + [row.get("output_allocation", {}).get("strategy")]
        if contract is not None and key != contract:
            raise ValueError(f"{api}: incompatible measurements")
        contract = key
        hardware = row["hardware"]
        samples = row.get("samples_us")
        if not isinstance(samples, list) or not samples or any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in samples):
            raise ValueError(f"{api}: invalid samples")
        if baseline == "torch" or api == "grouped_matmul_activation_quant":
            if api == "grouped_matmul_activation_quant" and impl == baseline:
                if (baseline != "native" or row.get("native_api") != "cann_ops_transformer.grouped_matmul_activation_quant"
                        or row.get("kernel_sequence") != ["GroupedMatmulActivationQuant"]):
                    raise ValueError("expected CANN grouped matmul activation quant")
            if api == "gemm_syrk" and impl == baseline:
                if row.get("kernel_sequence") not in (["aclnnMatmul_BatchMatMulV3Nd_BatchMatMulV3"],
                                                      ["aclnnMatmul_MatMulV3Common_MatMulV3"]):
                    raise ValueError("expected a single CANN MatMulV3 or BatchMatMulV3")
            warmup, count = (4, 50) if api == "gemm_syrk" and entry.get("model") else (20, 20)
            if (len(samples) != count or row.get("warmup_iterations") != warmup
                    or row.get("measured_iterations") != count or row.get("execution_mode") != "eager"
                    or not row.get("kernel_sequence") or len(row.get("marker_csv_lines", [])) != count
                    or not row["correctness"].get("outputs") or row.get("device") != "npu"
                    or "950DT" not in hardware or not math.isclose(median(samples), row["latency_us_median"])):
                raise ValueError(f"{api}: missing paired evidence")
        groups[impl].append(samples)
    sizes = {tuple(sorted(map(len, rounds))) for rounds in groups.values()}
    if len(sizes) != 1 or () in sizes:
        raise ValueError(f"{api}: incomplete or unequal samples")
    times = {name: median(v for batch in rounds for v in batch) for name, rounds in groups.items()}
    best = min(names, key=times.get)  # Preserve slowdowns against the reference.
    device = hardware.replace("Ascend950DT_9582", "950DT")
    dtype = input_dtype(entry)
    return {"winner": best, "timing": f"{device} · {dtype} · {METHODS[method]}",
            "latency_us": [times[baseline], times[best]]}


def fixed_case_latency(entry, row):
    """Validate one kernel trace. Wall time and stream timing are not interchangeable."""
    api = entry["api"]
    expected = dict(operator=api, shape=entry["shape"], dtype=entry["dtype"],
                    device="npu", measurement_method="msprof Task Duration(us)",
                    implementation="optimized", warmup_iterations=20, measured_iterations=20)
    if any(row.get(k) != v for k, v in expected.items()) or "950DT" not in row["hardware"]:
        raise ValueError(f"{api}: unexpected kernel workload")
    check = row["correctness"]
    if check.get("status") != "PASS" or not check.get("outputs") or not row.get("kernel_name"):
        raise ValueError(f"{api}: missing accuracy or kernel evidence")
    samples = row["samples_us"]
    if len(samples) != 20 or not all(math.isfinite(x) and x > 0 for x in samples):
        raise ValueError(f"{api}: expected 20 valid kernel samples")
    us = median(samples)
    if not math.isclose(us, row["latency_us_median"]):
        raise ValueError(f"{api}: inconsistent median")
    return us


def workload(row):
    dims = "×".join(map(str, row["shape"]))
    if row["operator"] in ("engram_mhc", "engram_mhc_backward"):
        dims += f" · K={row['inputs'][4][-1]}"
    elif row["operator"] == "grouped_matmul_activation_quant":
        e, blocks, *_ = row["inputs"][2]
        dims += f" · N={blocks * 32} · E={e}"
    return dims


def overview(entries, exports, limit=10):
    """Fold measured rows beyond the default README limit."""
    render_catalog(entries, exports)

    def part(items):
        groups = []
        for label, subset in (
                ("🔹 对比 CANN 原生算子", [e for e in items if "result" in e and e.get("baseline_label") != "单算子拼接"]),
                ("🔸 对比单算子拼接", [e for e in items if "result" in e and e.get("baseline_label") == "单算子拼接"]),
                ("独立耗时", [e for e in items if "absolute_us" in e])):
            if subset:
                body = render_catalog(subset, [e["api"] for e in subset], measured_only=True)
                groups.append(f"### {label}\n\n{body}")
        return "\n\n".join(groups)

    if len(entries) <= limit:
        return part(entries)
    ordered = sorted(entries, key=lambda item: not item.get("featured"))
    visible, extra = ordered[:limit], ordered[limit:]
    return (part(visible) + f"\n\n<details>\n<summary>展开其余 {len(extra)} 个算子</summary>\n\n"
            + part(extra) + "\n\n</details>")


def validate_baseline(entry, records):
    """Derive the public label from the executed workload, independent of the frontend."""
    api = entry["api"]
    reference = entry.get("baseline", "native")
    rows = [r for r in records if r["implementation"] == reference]
    if not rows:
        raise ValueError(f"{api}: no baseline samples")
    if api == "gemm_syrk":
        label = "CANN 矩阵乘"
    elif reference == "native":
        label = "CANN"
    else:
        if any(len(r.get("kernel_sequence", [])) < 2 for r in rows):
            raise ValueError(f"{api}: expected a composition of device tasks")
        label = "单算子拼接"
    if entry.get("baseline_label", "CANN") != label:
        raise ValueError(f"{api}: baseline label disagrees with measured route")


def catalog():
    tree = ast.parse((ROOT / "src/xpu_kernels/__init__.py").read_text(encoding="utf-8"))
    exports, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)]
    entries = json.loads(Path(__file__).with_name("operator_catalog.json").read_text(encoding="utf-8"))
    for entry in entries:
        api = entry["api"]
        if api not in exports or not api.isidentifier():
            raise ValueError(f"not exported: {api}")
        for name in ("README.md", "optimization.md"):
            if not (ROOT / "docs/operators" / api / name).is_file():
                raise ValueError(f"{api}: missing {name}")
        if "result" in entry or "absolute_us" in entry or ("status" in entry) == ("source" in entry):
            raise ValueError(f"{api}: require either a source or a pending status")
        if "source" in entry:
            name = entry["source"]
            if Path(name).name != name or not name.endswith(".jsonl"):
                raise ValueError(f"{api}: invalid source")
            with (ROOT / "results/benchmarks" / name).open(encoding="utf-8") as stream:
                records = [json.loads(line) for line in stream if line.strip()]
                if any(r["operator"] != api or r["measurement_method"] not in METHODS for r in records):
                    raise ValueError(f"{api}: expected only its msprof kernel records")
                if not entry.get("absolute_only"):
                    validate_baseline(entry, records)
                if entry.get("model"):
                    from extract_paired import validate_model_cases
                    validate_model_cases(api, records)
                shapes = list(dict.fromkeys(tuple(row["shape"]) for row in records))
                entry["matrix"] = []
                for shape in shapes:
                    sub = dict(entry, shape=list(shape))
                    rows = [r for r in records if tuple(r["shape"]) == shape]
                    if entry.get("absolute_only"):
                        row, = rows
                        us = fixed_case_latency(sub, row)
                        entry["matrix"].append((workload(row), None, us))
                        if list(shape) == entry["shape"]:
                            entry.update(absolute_us=us, workload=workload(row))
                    else:
                        best = select_best(sub, rows)
                        entry["matrix"].append((workload(rows[0]), *best["latency_us"]))
                        if list(shape) == entry["shape"]:
                            entry.update(result=best, workload=workload(rows[0]))
                            if entry.get("baseline_label") == "单算子拼接":
                                counts = []
                                for name in (entry["baseline"], best["winner"]):
                                    sizes = {len(r["kernel_sequence"]) for r in rows if r["implementation"] == name}
                                    if len(sizes) != 1 or 0 in sizes:
                                        raise ValueError(f"{api}: inconsistent kernel count for {name}")
                                    counts.append(sizes.pop())
                                entry["task_counts"] = tuple(counts)
                if tuple(entry["shape"]) not in shapes:
                    raise ValueError(f"{api}: missing representative input")
        if "gpu_source" in entry:
            if entry["gpu_source"] != "mhc-post-backward-gpu-ncu.jsonl" or api != "mhc_post_backward":
                raise ValueError("unexpected GPU kernel matrix")
            gpu = {}
            for line in (ROOT / "results/benchmarks" / entry["gpu_source"]).read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if (row["operator"] != api or row["hardware"] != "NVIDIA L20X"
                        or row["measurement_method"] != "Nsight Compute gpu__time_duration.sum"
                        or row["implementation"] != "tilelang" or row["dtype"] != entry["dtype"]
                        or row["correctness"]["status"] != "PASS"):
                    raise ValueError("unmatched GPU kernel record")
                values = row["samples_us"]
                dims = workload(row)
                if dims in gpu or not values or not all(math.isfinite(x) and x > 0 for x in values):
                    raise ValueError("invalid GPU samples")
                gpu[dims] = median(values)
            if set(gpu) != {dims for dims, _, _ in entry["matrix"]}:
                raise ValueError("GPU and NPU shapes differ")
            entry["gpu"] = gpu
    render_catalog(entries, exports)
    return entries, exports


def render_catalog(entries, exports, prefix="docs/operators/", *, measured_only=False):
    export_set = set(exports)
    if len(export_set) != len(exports):
        raise ValueError("duplicate export")
    rows, seen_apis, featured_count = list(_HEADER), set(), 0
    if measured_only:
        absolute_only = all("absolute_us" in item and "result" not in item for item in entries)
        show_tasks = all("task_counts" in item for item in entries)
        task_header = " 任务数 |" if show_tasks else ""
        task_align = " :---: |" if show_tasks else ""
        rows = [f"| 算子 | 加速比 | 典型输入 |{task_header} 基线 → 本库 (μs) |",
                f"| :--- | ---: | :--- |{task_align} ---: |"]
        if absolute_only:
            rows = ["| 算子 | 典型输入 | 本库 (μs) |", "| :--- | :--- | ---: |"]
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("invalid entry")
        api = _req_str(entry, "api", "entry")
        if api in seen_apis:
            raise ValueError(f"duplicate api: {api}")
        seen_apis.add(api)
        summary = _req_str(entry, "summary", api).replace("|", r"\|")
        featured = entry.get("featured", False)
        if not isinstance(featured, bool):
            raise ValueError(f"entry {api}: featured must be bool")
        if "result" in entry:
            data = entry["result"]
            nat_us, opt_us = data["latency_us"]
            shape_str = "×".join(map(str, entry["shape"]))
            timing = data["timing"]
            winner = data["winner"]
            summary += f" · `{winner}` · 对照 {entry.get('baseline_label', 'CANN')}"
            latency, result = f"{nat_us:.2f} → {opt_us:.2f}", f"{nat_us / opt_us:.2f}×"
            featured_count += int(featured)
        elif "absolute_us" in entry:
            if featured:
                raise ValueError("absolute timings cannot be featured as speedups")
            shape_str = "×".join(map(str, entry["shape"]))
            timing = f"950DT · {entry['scope']} · Kernel"
            latency = f"{entry['absolute_us']:.2f}"
            result = "固定用例通过"
        else:
            if featured:
                raise ValueError(f"entry {api}: unmeasured entry cannot be featured")
            status = _req_str(entry, "status", api).replace("|", r"\|")
            raw_shape = entry.get("shape")
            shape_str = (
                raw_shape.strip().replace("|", r"\|")
                if isinstance(raw_shape, str) and raw_shape.strip()
                else "×".join(str(d) for d in _parse_shape(raw_shape, api))
            )
            timing, latency, result = entry.get("scope", "—"), "—", status
        if featured_count > 2:
            raise ValueError("at most 2 featured charts allowed")
        doc = f"{prefix}{api}"
        if measured_only:
            title = entry.get("title", api)
            if api == "grouped_matmul_activation_quant":
                shape_str = entry.get("workload", shape_str)
            if dtype := input_dtype(entry):
                shape_str = f"{dtype} · {shape_str}"
            link = f"[{title}]({doc}/README.md)"
            if "result" in entry:
                ratio = f"[**{result}**]({doc}/optimization.md)"
                tasks = ""
                if show_tasks:
                    before, after = entry["task_counts"]
                    tasks = f" `{before} → {after}` |"
                if entry.get("matrix"):
                    delta = nat_us - opt_us
                    change = "节省" if delta >= 0 else "增加"
                    link = (f"<details><summary>{escape(title)}</summary>{escape(summary)}<br>"
                            f"{len(entry['matrix'])} 组输入 · 单次{change} {abs(delta):.2f} μs<br>"
                            f'<a href="{doc}/README.md">接口与示例</a></details>')
                pages = f"[↗]({PAGES_URL}#{api})"
                rows.append(f"| {link} | {ratio} {pages} | {shape_str} |{tasks} {nat_us:.2f} → {opt_us:.2f} |")
            elif absolute_only:
                rows.append(f"| {link} · [实测]({doc}/optimization.md) | {shape_str} | {latency} |")
            elif "absolute_us" in entry:
                rows.append(f"| {link} | [实测]({doc}/optimization.md) | {shape_str} | — → {latency} |")
            continue
        rows.append(f"| [`{api}`]({doc}/README.md) | [{summary}]({doc}/optimization.md) "
                    f"| {shape_str} | {timing} | {latency} | {result} |")
    if seen_apis != export_set:
        raise ValueError("entries and exports must match 1-to-1")
    return "\n".join(rows)
