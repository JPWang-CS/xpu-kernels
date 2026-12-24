"""Aggregate matched Eager and DeepJIT calls separated by Sin tasks."""
import argparse
import ast
import csv
from decimal import Decimal
import json
import math
import re
from pathlib import Path
from statistics import median


def aggregate(api, cases, tasks):
    ordered = sorted(tasks, key=lambda r: Decimal(r["Task Start Time(us)"].strip()))
    marks = [i for i, r in enumerate(ordered) if r["Op Name"] == "aclnnInplaceSin_SinAiCore_Sin"]
    warmup, count = (4, 50) if api == "gemm_syrk" and cases and cases[0]["measured_iterations"] == 50 else (20, 20)
    width = count + 1
    if not cases or len(cases) % 2 or len(marks) != width * len(cases):
        raise ValueError(f"{api}: incomplete pairs or unexpected marker count {len(marks)}")
    seen = set()
    for i, case in enumerate(cases):
        reference = "native" if api == "grouped_matmul_activation_quant" else "torch"
        impl = (reference, "optimized")[i % 2]
        if (case["operator"] != api or case["implementation"] != impl
                or case["device"] != "npu" or "950DT" not in case["hardware"]
                or case["correctness"]["status"] != "PASS" or not case["correctness"]["outputs"]
                or case["warmup_iterations"] != warmup or case["measured_iterations"] != count):
            raise ValueError("invalid workload")
        if i % 2:
            for key in ("shape", "inputs", "dtype", "hardware", "runtime", "torch"):
                if case[key] != cases[i - 1][key]:
                    raise ValueError(f"unmatched {key}")
        elif tuple(case["shape"]) in seen:
            raise ValueError("duplicate case")
        seen.add(tuple(case["shape"]))
        bounds = marks[i * width:(i + 1) * width]
        samples, spans, pattern = [], [], None
        for left, right in zip(bounds, bounds[1:]):
            group = ordered[left + 1:right]
            if any(r["Task Type"] not in {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"} for r in group):
                raise ValueError(f"{api}: unexpected task type, check for fallback")
            names = [r["Op Name"] for r in group]
            if impl == "native":
                # msprof may prefix the fused task with the preceding API or a generated suffix.
                if (len(group) != 1 or group[0]["Task Type"] != "MIX_AIC"
                        or not re.fullmatch(r"GroupedMatmulActivationQuant(?:_[0-9a-f]+_[0-9]+)?",
                                            group[0]["OP Type"])
                        or case.get("native_api") != "cann_ops_transformer.grouped_matmul_activation_quant"):
                    raise ValueError("expected exactly one CANN GroupedMatmulActivationQuant task")
                names = ["GroupedMatmulActivationQuant"]
            if not names or (pattern is not None and names != pattern):
                raise ValueError(f"{api}: unstable task sequence {names}")
            pattern = names
            target = [name for name in names if name == api or name.startswith("xpu_" + api)]
            if len(target) != int(impl == "optimized"):
                raise ValueError(f"{api}: unexpected route {names}")
            values = [float(r["Task Duration(us)"]) for r in group]
            if not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError("invalid duration")
            samples.append(math.fsum(values))
            spans.append([ordered[left]["line"], ordered[right]["line"]])
        yield dict(case, measurement_method="msprof Task Duration(us)",
                   measurement_scope="sum of device tasks per call, excluding Sin markers",
                   execution_mode="eager", kernel_sequence=pattern, marker_csv_lines=spans,
                   samples_us=samples, latency_us_median=median(samples))


def validate_model_cases(api, rows):
    """Do not let a truncated or small regression capture replace the model matrix."""
    source = Path(__file__).resolve().parents[1] / "src/xpu_kernels/profile_matrix.py"
    tree = ast.parse(source.read_text(encoding="utf8"))
    syrk, = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "SYRK_SHAPES" for t in n.targets)]
    expected = {
        "gemm_syrk": syrk,
        "muon_gram_ns": ((1792, 3584), (2304, 7168), (3584, 3584)),
        "engram_mhc_backward": ((1024, 4, 3584),),
        "grouped_matmul_activation_quant": ((4096, 3584), (4096, 7168)),
    }
    if api not in expected or tuple(tuple(r["shape"]) for r in rows) != tuple(
            shape for shape in expected[api] for _ in range(2)):
        raise ValueError(f"{api}: incomplete or unexpected network shapes")
    if api == "gemm_syrk" and any(r["measured_iterations"] != 50 or r["warmup_iterations"] != 4 for r in rows):
        raise ValueError("invalid SYRK model sampling protocol")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", action="store_true", help="Require the full model matrix")
    args = parser.parse_args()
    folder = args.folder
    cases = [json.loads(line) for line in (folder / "cases.jsonl").read_text(encoding="utf8").splitlines()]
    summary, = folder.rglob("op_summary*.csv")
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        tasks = [dict(r, line=i) for i, r in enumerate(csv.DictReader(stream), 2)]
    rows = list(aggregate(folder.name, cases, tasks))
    if args.model:
        validate_model_cases(folder.name, rows)
    suffix = "model" if args.model else "paired"
    output = Path("results/benchmarks") / f"{folder.name}-{suffix}.jsonl"
    output.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf8")
    for row in rows:
        print(folder.name, row["shape"], row["implementation"], len(row["kernel_sequence"]), row["latency_us_median"])


if __name__ == "__main__":
    main()
