"""Check the boundary between warmup and kernel samples."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.extract_kernel_matrix import extract


class KernelTraceTests(unittest.TestCase):
    def test_warmup_order_and_incomplete_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rms_norm"
            root.mkdir()
            case = dict(operator="rms_norm", device="npu", shape=[16], inputs=[[16]],
                        implementation="optimized", warmup_iterations=20, measured_iterations=20,
                        correctness={"status": "PASS", "outputs": [{"max_abs_error": 0}]})
            (root / "cases.jsonl").write_text(json.dumps(case), encoding="utf-8")
            csv = root / "op_summary.csv"
            header = "Op Name,Task Type,Task Start Time(us),Task Duration(us)\n"
            data = "".join(f"rms_norm,AI_VECTOR_CORE,{i},{i+1}\n" for i in reversed(range(41)))
            csv.write_text(header + data, encoding="utf-8")
            row, = extract(root)
            self.assertEqual(row["samples_us"], list(range(22, 42)))
            self.assertEqual(row["latency_us_median"], 31.5)
            for bad in (data.split("\n", 1)[1], data.replace("rms_norm", "other"),
                        data.replace(",40,41", ",40,nan")):
                csv.write_text(header + bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    list(extract(root))


class PairTests(unittest.TestCase):
    def test_paired_windows_exclude_warmup_and_markers(self):
        from tools.extract_paired import aggregate
        cases, tasks = [], []

        def add(name, duration):
            tasks.append({"Op Name": name, "Task Duration(us)": duration, "Task Type": "AI_CORE",
                          "Task Start Time(us)": str(len(tasks)), "line": len(tasks) + 2})

        marker = "aclnnInplaceSin_SinAiCore_Sin"
        for impl in ("torch", "optimized"):
            cases.append(dict(operator="test", implementation=impl, device="npu", hardware="950DT",
                              shape=[3], inputs=[[3]], dtype="bfloat16", runtime={}, torch="test",
                              warmup_iterations=20, measured_iterations=20,
                              correctness=dict(status="PASS", outputs=[{}])))
            add("warmup", 200)
            add(marker, 100)
            for _ in range(20):
                if impl == "torch":
                    add("gather", 2)
                    add("multiply", 5)
                else:
                    add("test", 3)
                add(marker, 100)
        rows = list(aggregate("test", cases, reversed(tasks)))
        self.assertEqual([r["latency_us_median"] for r in rows], [7, 3])
        with self.assertRaises(ValueError):
            list(aggregate("test", cases, tasks[:-1]))
        with self.assertRaises(ValueError):
            list(aggregate("test", cases, tasks[:2] + tasks[3:]))
        tasks[2]["Task Type"] = "AI_CPU"
        with self.assertRaises(ValueError):
            list(aggregate("test", cases, tasks))

    def test_reject_regression_shapes_as_model_evidence(self):
        from tools.extract_paired import validate_model_cases
        with self.assertRaises(ValueError):
            validate_model_cases("gemm_syrk", [{"shape": [513, 512]}] * 2)
        with self.assertRaises(ValueError):
            validate_model_cases("gemm_syrk", [{"shape": [5, 2304, 7168]}] * 2)
