from __future__ import annotations

import ast
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

_HEADER = (
    "| 算子 | 功能与方案 | 典型输入 | 设备与计时 | 原生 → 最优 (μs) | 加速比 / 状态 |",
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
METHODS = {"msprof Task Duration(us)": "Kernel", "torch.npu.Event.elapsed_time": "Event",
           "torch.cuda.Event.elapsed_time": "Event", "Nsight Compute gpu__time_duration.sum": "Kernel"}
MATCH = ("operator", "shape", "device", "hardware", "dtype", "measurement_method", "torch",
         "runtime", "warmup_iterations", "cache_policy", "clock_control", "measurement_scope",
         "numerical_contract", "execution_mode", "batches", "iterations_per_batch", "h_res")


def select_best(entry, records):
    """Pool all repeats for each accepted implementation at one fixed workload."""
    api = entry["api"]
    shape = _parse_shape(entry["shape"], api)
    names = entry["candidates"]
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name.isidentifier() for name in names)
            or len(set(names)) != len(names) or "native" in names):
        raise ValueError(f"{api}: invalid candidates")
    groups = {impl: [] for impl in ["native", *names]}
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
        samples = row.get("samples_us") if METHODS[method] == "Kernel" else row.get("latency_ms_samples")
        if not isinstance(samples, list) or not samples or any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in samples):
            raise ValueError(f"{api}: invalid samples")
        groups[impl].append(samples)
    sizes = {tuple(sorted(map(len, rounds))) for rounds in groups.values()}
    if len(sizes) != 1 or () in sizes:
        raise ValueError(f"{api}: incomplete or unequal samples")
    factor = 1000 if METHODS[method] == "Event" else 1
    times = {name: median(v * factor for batch in rounds for v in batch) for name, rounds in groups.items()}
    best = min(times, key=times.get)  # A regression must never displace the native path.
    device = hardware.replace("Ascend950DT_9582", "950DT")
    dtype = {"bfloat16": "BF16", "float16": "FP16"}.get(entry["dtype"], entry["dtype"])
    return {"winner": best, "timing": f"{device} · {dtype} · {METHODS[method]}",
            "latency_us": [times["native"], times[best]]}


def overview(entries, exports, limit=10):
    """Fold measured rows beyond the default README limit."""
    table = render_catalog(entries, exports, measured_only=True)
    if len(entries) <= limit:
        return table
    ordered = sorted(entries, key=lambda item: not item.get("featured"))
    visible, extra = ordered[:limit], ordered[limit:]
    def part(items):
        return render_catalog(items, [item["api"] for item in items], measured_only=True)
    return (part(visible) + f"\n\n<details>\n<summary>展开其余 {len(extra)} 个算子</summary>\n\n"
            + part(extra) + "\n\n</details>")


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
        if "result" in entry or ("status" in entry) == ("source" in entry):
            raise ValueError(f"{api}: require either a source or a pending status")
        if "source" in entry:
            name = entry["source"]
            if Path(name).name != name or not name.endswith(".jsonl"):
                raise ValueError(f"{api}: invalid source")
            with (ROOT / "results/benchmarks" / name).open(encoding="utf-8") as stream:
                entry["result"] = select_best(entry, (json.loads(line) for line in stream if line.strip()))
    render_catalog(entries, exports)
    return entries, exports


def render_catalog(entries, exports, prefix="docs/operators/", *, measured_only=False):
    export_set = set(exports)
    if len(export_set) != len(exports):
        raise ValueError("duplicate export")
    rows, seen_apis, featured_count = list(_HEADER), set(), 0
    if measured_only:
        rows = ["| 算子 | 典型输入 | 设备与计时 | 原生 → 最优 (μs) | 加速比 |",
                "| :--- | :--- | :--- | ---: | ---: |"]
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
            summary += f" · `{winner}`"
            latency, result = f"{nat_us:.2f} → {opt_us:.2f}", f"{nat_us / opt_us:.2f}×"
            featured_count += int(featured)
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
            if "result" not in entry:
                continue
            title = entry.get("title", api)
            rows.append(f"| [{title}]({doc}/optimization.md) | {shape_str} | {timing} "
                        f"| {latency} | **{result}** |")
            continue
        rows.append(f"| [`{api}`]({doc}/README.md) | [{summary}]({doc}/optimization.md) "
                    f"| {shape_str} | {timing} | {latency} | {result} |")
    if seen_apis != export_set:
        raise ValueError("entries and exports must match 1-to-1")
    return "\n".join(rows)
