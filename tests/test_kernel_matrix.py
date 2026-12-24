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
