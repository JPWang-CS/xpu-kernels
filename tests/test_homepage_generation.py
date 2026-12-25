"""Regression tests for the generated operator catalog and featured measurements."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from homepage_catalog import catalog, homepage_entries, fixed_case_latency, render_catalog, select_best
from render_native_comparisons import BEGIN, END, homepage
from render_homepage_charts import featured_chart, speedup_map


class HomepageGenerationTests(unittest.TestCase):
    def test_generated_documents(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        block = text.split(BEGIN, 1)[1].split(END, 1)[0].strip()
        self.assertEqual(block, homepage())
        entries, exports = catalog()
        index = (ROOT / "docs/operators/README.md").read_text(encoding="utf-8")
        self.assertIn(render_catalog(entries, exports, prefix=""), index)
        matrix = (ROOT / "docs/performance/kernel-matrix.md").read_text(encoding="utf-8")
        for entry in entries:
            api = entry["api"]
            measured = "result" in entry or "absolute_us" in entry
            if not entry.get("homepage", True):
                self.assertNotIn(api, block)
                self.assertIn(f"[`{api}`]", index)
                self.assertIn(entry["source"], matrix)
                continue
            self.assertEqual(block.count(f"/{api}/README.md"), int(measured))
            self.assertEqual(block.count(f"/{api}/optimization.md"), int(measured))
            self.assertIn(f"[`{api}`]", index)
            if measured:
                row = next(line for line in block.splitlines() if f"/{api}/README.md" in line)
                dtype = entry.get("scope") or {"bfloat16": "BF16", "float16": "FP16", "float32": "FP32"}.get(
                    entry["dtype"], entry["dtype"])
                shape = "×".join(map(str, entry["shape"]))
                self.assertTrue(row.split("|")[3 if "result" in entry else 2].strip().startswith(f"{dtype} · {shape}"))
                self.assertIn(entry["source"], matrix)
                for dims, base, value in entry["matrix"]:
                    if base:
                        self.assertIn(f"| {dims} | {base:.2f} | {value:.2f} | {base/value:.2f}× |", matrix)
                    else:
                        self.assertIn(f"| {dims} | — | {value:.2f} |", matrix)
                if "result" in entry:
                    base, value = entry["result"]["latency_us"]
                    self.assertIn(f"| {base:.2f} → {value:.2f} |", row)
                    self.assertIn(f"[**{base/value:.2f}×**]", row.split("|")[2])
        self.assertNotIn("Event", text)
        self.assertNotIn("benchmark-moe.png", block)
        self.assertNotIn("待设备验证", text)
        self.assertNotIn("#moe", text)
        chart = featured_chart(entries)
        self.assertEqual("benchmark-featured.png" in block, bool(chart))
        for panel in chart["cases"] if chart else []:
            native, winner = panel["latency_us"]
            self.assertIn(f"{native:.2f} → {winner:.2f}", block)

    def test_pages_matches_all_inputs_for_displayed_operators(self):
        import json
        from render_homepage_performance import benchmarks_json
        entries, _ = catalog()
        data = json.loads(benchmarks_json(entries))
        entries = homepage_entries(entries)
        saved = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, data)
        ops = {op["api"]: op for op in data["operators"]}
        self.assertEqual(len(ops), len(data["operators"]))
        self.assertEqual(set(ops), {e["api"] for e in entries if "result" in e})
        block = homepage()
        for e in entries:
            if "result" not in e:
                continue
            op = ops[e["api"]]
            self.assertIn(data["pages"].rstrip("/") + "/#" + e["api"], block)
            self.assertEqual(op["shape"], e["workload"])
            self.assertEqual(op["category"], e["category"])
            self.assertEqual(op["baseline"], e.get("baseline_label", "CANN"))
            self.assertEqual([(r["shape"], r["base_us"], r["xpu_us"]) for r in op["rows"]],
                             e["matrix"])
        self.assertEqual(json.loads(benchmarks_json([{"absolute_us": 3}, {"status": "pending"}]))["operators"], [])

    def test_speedup_map_uses_representative_pairs(self):
        entries, _ = catalog()
        entries = homepage_entries(entries)
        points = speedup_map(entries)
        self.assertIn("benchmark-speedups.gif", homepage())
        self.assertEqual([p["base_us"] for p in points], sorted(p["base_us"] for p in points))
        self.assertCountEqual([p["api"] for p in points], [e["api"] for e in entries if "result" in e])
        for point in points:
            entry = next(e for e in entries if e["api"] == point["api"])
            self.assertEqual([point["base_us"], point["xpu_us"]], list(entry["result"]["latency_us"]))
            self.assertEqual(point["category"], entry["category"])
            self.assertEqual(point["baseline"], entry.get("baseline_label", "CANN"))
        self.assertEqual(speedup_map([{"absolute_us": 2.5}]), [])

    def test_homepage_comparison_tables(self):
        import json
        from render_homepage_performance import benchmarks_json

        entries, _ = catalog()
        block = homepage()
        self.assertNotIn("任务数", block)
        self.assertIn("### ⚡ 算子优化", block)
        self.assertNotIn("对比单算子拼接", block)
        optimized, fused = block.split("### 🔥 融合算子", 1)
        header = "| 算子 | 加速比 | 典型输入 | 基线 → XPU（μs） |"
        measured = [entry for entry in homepage_entries(entries) if "result" in entry]
        groups = (
            (optimized, [e for e in measured if e["category"] == "optimization"]),
            (fused, [e for e in measured if e["category"] == "fusion"]),
        )
        for section, expected in groups:
            lines = section.splitlines()
            self.assertEqual(lines.count(header), 1)
            start = lines.index(header)
            table = []
            for line in lines[start:]:
                if not line.startswith("|"):
                    break
                table.append(line)
            self.assertEqual(len(table), len(expected) + 2)
            for row in table:
                self.assertTrue(row.endswith("|"), row)
                self.assertEqual(len(row[1:-1].split("|")), 4, row)
            for cell in table[1][1:-1].split("|"):
                self.assertRegex(cell.strip(), r"^:?-+:?$")
            for entry in expected:
                target = f"/{entry['api']}/README.md"
                self.assertEqual(sum(target in row for row in table[2:]), 1, target)

        for entry in entries:
            self.assertNotIn("task_counts", entry)
        operators = json.loads(benchmarks_json(entries))["operators"]
        self.assertTrue(operators)
        for op in operators:
            self.assertNotIn("task_counts", op)
        page_html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        self.assertNotIn("task_counts", page_html)
        self.assertNotIn('id="tasks"', page_html)
        self.assertNotRegex(block, r"\d+ 组(?:输入|模型尺寸| Ascend| NVIDIA)")
        self.assertNotRegex(block, r"\d+ 个算子\*\*")
        self.assertNotIn("totalCases", page_html)
        self.assertNotIn("个算子", page_html)

    def test_homepage_section_order(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        sections = ['id="top"', 'id="benchmarks"', 'benchmark-speedups.gif', 'id="operators"',
                    '### ⚡ 算子优化', '### 🔥 融合算子', 'id="quick-start"', 'id="inside"', '(LICENSE)']
        positions = [text.index(section) for section in sections]
        self.assertEqual(positions, sorted(positions))

    def test_category_is_independent_of_baseline(self):
        import json
        from render_homepage_performance import benchmarks_json

        entries, _ = catalog()
        item = dict(next(e for e in entries if e["api"] == "rms_norm"), category="fusion")
        block = homepage(([item], [item["api"]]))
        self.assertIn("### 🔥 融合算子", block)
        self.assertNotIn("### ⚡ 算子优化", block)
        for record in (speedup_map([item])[0], json.loads(benchmarks_json([item]))["operators"][0]):
            self.assertEqual(record["category"], "fusion")
            self.assertEqual(record["baseline"], "CANN")

    def test_absolute_measurement_never_becomes_speedup(self):
        entry = dict(api="demo", title="Demo", summary="Fixed case", shape=[16, 128],
                     dtype="bfloat16", source="demo.jsonl", scope="BF16")
        row = dict(operator="demo", shape=entry["shape"], dtype="bfloat16",
                   implementation="optimized", kernel_name="demo", device="npu",
                   hardware="Ascend950DT_9582", measurement_method="msprof Task Duration(us)",
                   warmup_iterations=20, measured_iterations=20,
                   samples_us=list(range(1, 21)), latency_us_median=10.5,
                   correctness=dict(status="PASS", outputs=[dict(max_abs_error=0)]))
        entry["absolute_us"] = fixed_case_latency(entry, row)
        page = homepage(([entry], ["demo"]))
        self.assertIn("| 10.50 |", page)
        self.assertNotIn("加速比", page)
        self.assertNotIn("×**", page)
        for changes in (dict(measured_iterations=8), dict(latency_us_median=1), dict(hardware="CPU"),
                        dict(samples_us=[float("nan")] * 20),
                        dict(correctness={"status": "FAIL", "outputs": []})):
            with self.assertRaises(ValueError):
                fixed_case_latency(entry, dict(row, **changes))

    def test_cannot_relabel_composed_baseline(self):
        from homepage_catalog import validate_baseline
        entry = dict(api="example", baseline="torch", baseline_label="单算子拼接")
        rows = [dict(implementation="torch", kernel_sequence=["Cast", "Gather"])]
        validate_baseline(entry, rows)
        with self.assertRaises(ValueError):
            validate_baseline(dict(entry, baseline_label="CANN"), rows)
        with self.assertRaises(ValueError):
            validate_baseline(entry, [dict(implementation="torch", kernel_sequence=["MatMulV3"])])

    def test_grouped_native_evidence_required(self):
        import json
        entries, _ = catalog()
        item = next(e for e in entries if e["api"] == "grouped_matmul_activation_quant")
        self.assertEqual(item["baseline"], "native")
        path = ROOT / "results/benchmarks" / item["source"]
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        for row in rows:
            if row["implementation"] == "native":
                row["kernel_sequence"] = ["Cast", "BatchMatMulV3", "Gelu"]
        with self.assertRaisesRegex(ValueError, "expected CANN"):
            select_best(item, rows)

    def test_export_and_feature_guards(self):
        entries, exports = catalog()
        for bad in [entries[1:], entries + entries[:1]]:
            with self.assertRaises(ValueError):
                render_catalog(bad, exports)
        pending = dict(api="future", summary="example", shape=[1], status="pending", featured=True)
        with self.assertRaises(ValueError):
            render_catalog([pending], ["future"])
        measured = dict(pending, result=dict(timing="Kernel", winner="fast", latency_us=[3, 2]))
        with self.assertRaises(ValueError):
            render_catalog([dict(measured, api=name) for name in "abc"], list("abc"))

    def test_overflow_preserves_each_api_once(self):
        rows = [dict(api=f"op{i}", shape=[1], summary="demo",
                     result=dict(timing="Kernel", winner="fast", latency_us=[3, 2])) for i in range(15)]
        rows[-1].update(featured=True, title="demo")
        pending = dict(api="future", summary="future", shape=[1], status="pending")
        page = homepage(([pending, *rows], ["future", *[row["api"] for row in rows]]))
        self.assertNotIn("future", page)
        visible, more = page.split("<details>\n<summary>展开其余 5 个算子</summary>")
        self.assertIn("/op14/optimization.md", visible)
        self.assertEqual(visible.count("/optimization.md"), 10)
        self.assertEqual(more.rsplit("</details>", 1)[0].count("/optimization.md"), 5)
        for row in rows:
            self.assertEqual(page.count(f"/{row['api']}/optimization.md"), 1)


class WinnerTests(unittest.TestCase):
    def setUp(self):
        self.entry = dict(api="demo", shape=[16], dtype="bfloat16", candidates=["a", "b"])
        self.rows = [dict(operator="demo", shape=[16], implementation=name, hardware="test",
                          dtype="bfloat16", correctness={"status": "PASS"}, samples_us=samples,
                          measurement_method="msprof Task Duration(us)")
                     for name, samples in [("native", [10, 10, 10]), ("a", [1, 8, 8]), ("b", [5, 5, 7])]]

    def test_best_median_not_single_fastest_sample(self):
        result = select_best(self.entry, self.rows)
        self.assertEqual(result["winner"], "b")
        self.assertEqual(result["latency_us"], [10, 5])
        self.rows[0]["samples_us"] = [2, 2, 2]
        self.assertEqual(select_best(self.entry, self.rows)["winner"], "b")

    def test_slowdown_is_visible(self):
        self.rows[0]["samples_us"] = [2, 2, 2]
        result = select_best(self.entry, self.rows)
        self.assertEqual(result["latency_us"], [2, 5])
        entry = dict(self.entry, summary="demo", result=result)
        entry["matrix"] = [("test", 2, 5)]
        block = homepage(([entry], ["demo"]))
        self.assertIn("0.40×", block)
        self.assertNotIn("慢于基线", block)
        self.assertNotIn("单次增加", block)

    def test_one_api_publishes_only_the_winning_variant(self):
        entry = dict(self.entry, title="Demo", summary="sample", featured=True,
                     result=select_best(self.entry, self.rows))
        page = homepage(([entry], ["demo"]))
        self.assertEqual(page.count("/demo/README.md"), 1)
        self.assertEqual(page.count("/demo/optimization.md"), 1)
        self.assertIn("`b`", render_catalog([entry], ["demo"]))
        self.assertNotIn("`a`", page)
        panels = featured_chart([entry])["cases"]
        self.assertEqual([panel["winner"] for panel in panels], ["b"])

    def test_cannot_omit_a_faster_accepted_candidate(self):
        with self.assertRaisesRegex(ValueError, "missing from candidates"):
            select_best(dict(self.entry, candidates=["a"]), self.rows)

    def test_candidate_ties_follow_catalog_order(self):
        for row in self.rows:
            row["samples_us"] = [5, 5, 5]
        self.assertEqual(select_best(self.entry, self.rows)["winner"], "a")
        self.rows[0]["samples_us"] = [6, 6, 6]
        self.assertEqual(select_best(self.entry, reversed(self.rows))["winner"], "a")

    def test_reject_incompatible_or_incomplete_data(self):
        for change in [dict(hardware="other"), dict(correctness={"status": "FAIL"}),
                       dict(shape=[32]), dict(measurement_method="torch.npu.Event.elapsed_time"),
                       dict(samples_us=[1]), dict(samples_us=[1, 2, float("nan")])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                select_best(self.entry, self.rows[:2] + [dict(self.rows[2], **change)])

    def test_stream_timings_cannot_enter_kernel_table(self):
        rows = [dict(row, measurement_method="torch.npu.Event.elapsed_time",
                     latency_ms_samples=[x / 1000 for x in row["samples_us"]]) for row in self.rows]
        with self.assertRaises(ValueError):
            select_best(self.entry, rows)
