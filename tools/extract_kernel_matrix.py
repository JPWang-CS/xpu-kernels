"""Convert a completed profile_matrix capture to portable kernel samples."""
import argparse
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from statistics import median


def extract(folder):
    api = folder.name
    cases = [json.loads(line) for line in (folder / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    summary, = folder.rglob("op_summary*.csv")
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        tasks = [(i, r) for i, r in enumerate(csv.DictReader(stream), 2)
                 if r["Task Type"] in {"AI_VECTOR_CORE", "MIX_AIC", "AI_CORE", "MIX_AIV"}]
    tasks.sort(key=lambda t: Decimal(t[1]["Task Start Time(us)"].strip()))
    ordered = tasks
    if api == "muon_gram_ns":
        tasks = [t for t in ordered if t[1]["Op Name"] != "aclnnInplaceCopy_TransposeAiCore_Transpose"]
    if not cases or len(tasks) != 41 * len(cases):
        raise ValueError(f"{api}: incomplete trace or unexpected compute tasks ({len(tasks)})")
    for i, case in enumerate(cases):
        if (case["operator"] != api or case["device"] != "npu" or case["correctness"]["status"] != "PASS"
                or not case["correctness"]["outputs"] or case["warmup_iterations"] != 20
                or case["measured_iterations"] != 20 or case["shape"] != case["inputs"][0]):
            raise ValueError(f"{api}: unexpected workload")
        block = tasks[i * 41:(i + 1) * 41]
        (name, kind), = {(r["Op Name"], r["Task Type"]) for _, r in block}
        pattern = {"gemm_syrk": r"xpu_gemm_syrk_bf16_m\d+", "muon_gram_ns": "xpu_muon_gram_ns",
                   "engram_mhc": r"xpu_engram_mhc_\w+_nobn",
                   "engram_mhc_backward": "xpu_engram_mhc_backward_bf16",
                   "grouped_matmul_activation_quant": "xpu_grouped_matmul_activation_quant_mxfp8"}.get(api, api)
        if case["implementation"] == "native" and api == "rms_norm":
            pattern = "RmsNorm"
        elif case["implementation"] != "optimized":
            raise ValueError("unknown implementation")
        if not re.fullmatch(pattern, name):
            raise ValueError(f"{api}: unexpected kernel {name}")
        measured = block[21:]
        samples = [float(r["Task Duration(us)"]) for _, r in measured]
        if not all(math.isfinite(v) and v > 0 for v in samples):
            raise ValueError("invalid kernel duration")
        extra = {}
        if api == "muon_gram_ns":
            rows, cols = case["shape"][-2:]
            offsets = range(-int(rows < cols), 1 + int(rows != cols))
            groups = []
            for task in measured:
                pos = ordered.index(task)
                group = [ordered[pos + offset] for offset in offsets]
                if any(r["Op Name"] != "aclnnInplaceCopy_TransposeAiCore_Transpose"
                       for line, r in group if line != task[0]):
                    raise ValueError("missing Muon layout conversion")
                groups.append(group)
            extra = dict(main_kernel_samples_us=samples, measurement_scope="sum of compute and layout kernels",
                         task_lines_per_call=[[n for n, _ in group] for group in groups])
            samples = [sum(float(r["Task Duration(us)"]) for _, r in group) for group in groups]
        yield dict(case, **extra, measurement_method="msprof Task Duration(us)", kernel_name=name, task_type=kind,
                   source_csv_lines=[n for n, _ in measured], samples_us=samples, latency_us_median=median(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    records = list(extract(args.folder))
    path = Path("results/benchmarks") / f"{args.folder.name}-msprof.jsonl"
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records), encoding="utf-8")
    for row in records:
        print(row["kernel_name"], row["shape"], row["latency_us_median"])


if __name__ == "__main__":
    main()
