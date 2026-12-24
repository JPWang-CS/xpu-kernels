from __future__ import annotations

from contextlib import contextmanager
import io
import json
from pathlib import Path
import statistics
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

from xpu_kernels._training_workload import OPERATORS


class _FakeNpuTensor:
    """Minimal NPU-tagged wrapper around a CPU tensor for host-side unit tests."""

    def __init__(self, tensor):
        self._tensor = tensor
        self.device = SimpleNamespace(type="npu")
        self.shape = tensor.shape
        self.dtype = tensor.dtype

    def numel(self) -> int:
        return int(self._tensor.numel())

    def detach(self):
        return self

    def cpu(self):
        return self._tensor

    def to(self, device):
        if device == "npu":
            return self
        return self._tensor.to(device)


class _HostInput:
    """Tracks host-to-NPU transfers so tests can verify input residency."""

    def __init__(self, tensor, counter: list[int]):
        self._tensor = tensor
        self._counter = counter
        self.shape = tensor.shape
        self.dtype = tensor.dtype

    def to(self, device):
        if device == "npu":
            self._counter[0] += 1
            return _FakeNpuTensor(self._tensor)
        return self._tensor.to(device)


class _FakeStream:
    def __init__(self, is_default: bool = False):
        self.is_default = is_default
        self.waited_streams = []
        self.sync_count = 0

    def wait_stream(self, other):
        self.waited_streams.append(other)

    def synchronize(self):
        self.sync_count += 1


class _FakeEvent:
    def __init__(self, elapsed_ms_iter):
        self._elapsed_ms_iter = elapsed_ms_iter
        self.recorded_stream = None
        self.sync_count = 0

    def record(self, stream):
        self.recorded_stream = stream

    def synchronize(self):
        self.sync_count += 1

    def elapsed_time(self, end_event) -> float:
        return next(self._elapsed_ms_iter)


class _FakeNpuModule:
    def __init__(self, batch_elapsed_ms: list[float]):
        self.default_stream = _FakeStream(is_default=True)
        self.active_stream = self.default_stream
        self.created_streams: list[_FakeStream] = []
        self.device_sync_count = 0
        self._elapsed_iter = iter(batch_elapsed_ms)

    def is_available(self) -> bool:
        return True

    def current_device(self) -> int:
        return 0

    def get_device_name(self, device_index: int = 0) -> str:
        return "Ascend950_FAKE"

    @contextmanager
    def device(self, device_index: int):
        yield

    def current_stream(self, device_index: int = 0):
        return self.default_stream

    def Stream(self):
        stream = _FakeStream(is_default=False)
        self.created_streams.append(stream)
        return stream

    @contextmanager
    def stream(self, target_stream):
        previous = self.active_stream
        self.active_stream = target_stream
        try:
            yield
        finally:
            self.active_stream = previous

    def Event(self, enable_timing: bool = False):
        return _FakeEvent(self._elapsed_iter)

    def synchronize(self):
        self.device_sync_count += 1


def _synthetic_case(api: str, h2d_counter: list[int]):
    if api == "gemm_syrk":
        a = torch.ones((4, 4), dtype=torch.bfloat16)
        ref = torch.full((4, 4), 4.0, dtype=torch.bfloat16)
        actual = _FakeNpuTensor(ref.clone())
        return (_HostInput(a, h2d_counter),), ref, actual
    if api == "muon_gram_ns":
        g = torch.ones((4, 4), dtype=torch.bfloat16)
        ref = torch.full((4, 4), 0.5, dtype=torch.float64)
        actual = _FakeNpuTensor(ref.to(torch.bfloat16))
        return (_HostInput(g, h2d_counter),), ref, actual
    if api == "engram_mhc":
        x = torch.ones((2, 4, 4), dtype=torch.bfloat16)
        h_out = torch.ones((2, 4), dtype=torch.bfloat16)
        ref = torch.full((2, 4, 4), 1.5, dtype=torch.float64)
        actual = _FakeNpuTensor(ref.to(torch.bfloat16))
        return (_HostInput(x, h2d_counter), _HostInput(h_out, h2d_counter)), ref, actual
    if api == "engram_mhc_backward":
        x = torch.ones((2, 4, 4), dtype=torch.bfloat16)
        refs = tuple(torch.ones((2, 4), dtype=torch.float64) for _ in range(10)) + (
            torch.empty((0,), dtype=torch.float64),
        )
        actual = tuple(_FakeNpuTensor(r.to(torch.bfloat16)) for r in refs[:-1]) + (
            _FakeNpuTensor(torch.empty((0,), dtype=torch.float32)),
        )
        return (_HostInput(x, h2d_counter),), refs, actual
    if api == "grouped_matmul_activation_quant":
        fp8 = torch.float8_e4m3fn
        x = torch.ones((4, 4), dtype=fp8)
        groups = torch.tensor([2, 4], dtype=torch.int64)
        y_ref = torch.ones((4, 4), dtype=fp8)
        scale_ref = torch.tensor([[127, 128], [126, 129]], dtype=torch.uint8)
        actual = (_FakeNpuTensor(y_ref.clone()), _FakeNpuTensor(scale_ref.clone()))
        return (_HostInput(x, h2d_counter), _HostInput(groups, h2d_counter)), (y_ref, scale_ref), actual
    raise AssertionError(f"unexpected operator {api}")


@unittest.skipIf(torch is None, "PyTorch unavailable")
class TrainingWorkloadBenchTests(unittest.TestCase):
    def test_cli_bench_all_five_operators_jsonl_and_residency(self):
        from xpu_kernels import cli
        import xpu_kernels

        warmup = 20
        batches = 10
        iterations_per_batch = 50
        # 1.0..10.0 ms total per 50-iter batch => 20..200 us per call, median = 110 us.
        batch_elapsed_ms = [float(i + 1) for i in range(batches)]
        expected_samples_us = [ms / iterations_per_batch * 1000.0 for ms in batch_elapsed_ms]
        expected_median_us = statistics.median(expected_samples_us)

        with tempfile.TemporaryDirectory() as tmpdir:
            for api in OPERATORS:
                with self.subTest(operator=api):
                    h2d_counter = [0]
                    values, ref, actual = _synthetic_case(api, h2d_counter)
                    fake_npu = _FakeNpuModule(batch_elapsed_ms)
                    call_streams = []

                    def fake_op(*args, _actual=actual, _fake_npu=fake_npu, _streams=call_streams):
                        _streams.append(_fake_npu.active_stream)
                        return _actual

                    workload_mod = SimpleNamespace(case=lambda _v=values, _r=ref: (_v, _r))
                    out_file = Path(tmpdir) / f"{api}.jsonl"
                    stdout = io.StringIO()

                    with (
                        mock.patch.object(torch, "npu", fake_npu, create=True),
                        mock.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(__version__="2.5.0+fake")}),
                        mock.patch("xpu_kernels.environment.require_device", return_value=None),
                        mock.patch("xpu_kernels.bench._cann_version", return_value="8.2.RC1-fake"),
                        mock.patch.object(xpu_kernels, api, fake_op),
                        mock.patch(
                            "xpu_kernels._training_workload.import_module",
                            side_effect=lambda name, package=None: (
                                xpu_kernels if name == "xpu_kernels" else workload_mod
                            ),
                        ),
                        mock.patch("sys.stdout", stdout),
                    ):
                        rc = cli.main([
                            "bench",
                            "--device", "npu",
                            "--operator", api,
                            "--warmup", str(warmup),
                            "--batches", str(batches),
                            "--iterations-per-batch", str(iterations_per_batch),
                            "--output", str(out_file),
                        ])

                    self.assertEqual(rc, 0)
                    # Inputs transferred to NPU once and kept resident for check, warmup, and timing.
                    self.assertEqual(h2d_counter[0], len(values))
                    # 1 non-default-stream accuracy check + warmup + batches * iterations_per_batch.
                    self.assertEqual(len(call_streams), 1 + warmup + batches * iterations_per_batch)
                    self.assertFalse(call_streams[0].is_default)
                    self.assertEqual(fake_npu.created_streams[0].waited_streams, [fake_npu.default_stream])
                    self.assertEqual(fake_npu.created_streams[0].sync_count, 1)
                    self.assertGreaterEqual(fake_npu.device_sync_count, 1)
                    self.assertTrue(all(stream.is_default for stream in call_streams[1:]))

                    # Per-output accuracy logs emitted.
                    self.assertIn(f"ACCURACY {api} output[0]", stdout.getvalue())

                    lines = out_file.read_text(encoding="utf-8").splitlines()
                    self.assertEqual(len(lines), 1)
                    record = json.loads(lines[0])

                    self.assertEqual(record["operator"], api)
                    self.assertEqual(record["device"], "npu")
                    self.assertEqual(record["hardware"], "Ascend950_FAKE")
                    self.assertEqual(record["runtime"], {"torch_npu": "2.5.0+fake", "cann_version": "8.2.RC1-fake"})
                    self.assertEqual(record["warmup_iterations"], warmup)
                    self.assertEqual(record["batches"], batches)
                    self.assertEqual(record["iterations_per_batch"], iterations_per_batch)
                    self.assertEqual(record["latency_unit"], "us")
                    self.assertEqual(len(record["latency_us_samples"]), batches)
                    for got, exp in zip(record["latency_us_samples"], expected_samples_us):
                        self.assertAlmostEqual(got, exp, places=6)
                    self.assertAlmostEqual(record["latency_us_median"], expected_median_us, places=6)
                    self.assertAlmostEqual(record["latency_ms_median"], expected_median_us / 1000.0, places=9)

                    # Actual input/output shapes and dtypes recorded.
                    self.assertEqual(len(record["inputs"]), len(values))
                    self.assertEqual(record["inputs"][0]["shape"], list(values[0].shape))
                    self.assertEqual(record["inputs"][0]["device"], "npu")

                    # Smoke check is never mislabeled as full precision validation.
                    correctness = record["correctness"]
                    self.assertEqual(correctness["status"], "SMOKE_PASS")
                    self.assertFalse(correctness["full_precision_validated"])
                    self.assertEqual(correctness["precision_21"], "NOT_RUN")
                    self.assertEqual(correctness["stream"], "non_default_npu_stream")
                    if api == "grouped_matmul_activation_quant":
                        scale_entry = correctness["outputs"][1]
                        self.assertEqual(scale_entry["name"], "y_scale")
                        self.assertEqual(scale_entry["check"], "exact_bytes")
                        self.assertTrue(scale_entry["exact_byte_equal"])
                        self.assertEqual(scale_entry["mismatched_bytes"], 0)

                    # No fabricated baseline.
                    self.assertEqual(record["native_baseline"]["status"], "unavailable")
                    self.assertIsNone(record["baseline_best_ms"])
                    self.assertIsNone(record["speedup_vs_baseline"])

    def test_rejects_scale_byte_mismatch(self):
        from xpu_kernels import cli
        import xpu_kernels

        h2d_counter = [0]
        values, (y_ref, scale_ref), (y_actual, _) = _synthetic_case("grouped_matmul_activation_quant", h2d_counter)
        bad_scale = scale_ref.clone()
        bad_scale[0, 0] ^= 1
        actual = (y_actual, _FakeNpuTensor(bad_scale))
        fake_npu = _FakeNpuModule([1.0])
        workload_mod = SimpleNamespace(case=lambda: (values, (y_ref, scale_ref)))
        stderr = io.StringIO()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "should_not_exist.jsonl"
            with (
                mock.patch.object(torch, "npu", fake_npu, create=True),
                mock.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(__version__="2.5.0+fake")}),
                mock.patch("xpu_kernels.environment.require_device", return_value=None),
                mock.patch.object(xpu_kernels, "grouped_matmul_activation_quant", return_value=actual),
                mock.patch(
                    "xpu_kernels._training_workload.import_module",
                    side_effect=lambda name, package=None: (
                        xpu_kernels if name == "xpu_kernels" else workload_mod
                    ),
                ),
                mock.patch("sys.stderr", stderr),
                mock.patch("sys.stdout", io.StringIO()),
            ):
                rc = cli.main([
                    "bench", "--device", "npu", "--operator", "grouped_matmul_activation_quant",
                    "--warmup", "1", "--batches", "1", "--iterations-per-batch", "1",
                    "--output", str(out_file),
                ])

            self.assertEqual(rc, 2)
            self.assertIn("scale bytes mismatch", stderr.getvalue())
            self.assertFalse(out_file.exists())

    def test_rejects_non_finite_and_shape_mismatch(self):
        from xpu_kernels import cli
        import xpu_kernels

        for label, bad_tensor, expected_msg in (
            ("non_finite", torch.full((4, 4), float("nan"), dtype=torch.bfloat16), "non-finite"),
            ("bad_shape", torch.ones((4, 5), dtype=torch.bfloat16), "shape mismatch"),
        ):
            with self.subTest(case=label):
                h2d_counter = [0]
                values, ref, _ = _synthetic_case("gemm_syrk", h2d_counter)
                fake_npu = _FakeNpuModule([1.0])
                workload_mod = SimpleNamespace(case=lambda _v=values, _r=ref: (_v, _r))
                stderr = io.StringIO()
                with tempfile.TemporaryDirectory() as tmpdir:
                    out_file = Path(tmpdir) / f"{label}.jsonl"
                    with (
                        mock.patch.object(torch, "npu", fake_npu, create=True),
                        mock.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(__version__="2.5.0+fake")}),
                        mock.patch("xpu_kernels.environment.require_device", return_value=None),
                        mock.patch.object(xpu_kernels, "gemm_syrk", return_value=_FakeNpuTensor(bad_tensor)),
                        mock.patch(
                            "xpu_kernels._training_workload.import_module",
                            side_effect=lambda name, package=None: (
                                xpu_kernels if name == "xpu_kernels" else workload_mod
                            ),
                        ),
                        mock.patch("sys.stderr", stderr),
                        mock.patch("sys.stdout", io.StringIO()),
                    ):
                        rc = cli.main([
                            "bench", "--device", "npu", "--operator", "gemm_syrk",
                            "--warmup", "1", "--batches", "1", "--iterations-per-batch", "1",
                            "--output", str(out_file),
                        ])
                    self.assertEqual(rc, 2)
                    self.assertIn(expected_msg, stderr.getvalue())
                    self.assertFalse(out_file.exists())

    def test_rejects_invalid_bench_arguments(self):
        from xpu_kernels import cli

        bad_invocations = (
            ["bench", "--device", "cuda", "--operator", "gemm_syrk"],
            ["bench", "--device", "npu", "--operator", "gemm_syrk", "--native-reference"],
            ["bench", "--device", "npu", "--operator", "gemm_syrk", "--implementations", "native"],
            ["bench", "--device", "npu", "--operator", "gemm_syrk", "--shapes", "16x16"],
            ["bench", "--device", "npu", "--operator", "gemm_syrk", "--batches", "0"],
            ["bench", "--device", "npu", "--operator", "gemm_syrk", "--iterations-per-batch", "0"],
            ["bench", "--device", "npu", "--operator", "gemm_syrk", "--warmup", "-1"],
        )
        for argv in bad_invocations:
            with self.subTest(argv=argv), mock.patch("sys.stderr", io.StringIO()):
                self.assertEqual(cli.main(argv), 2)

    def test_existing_build_and_test_paths_preserved(self):
        from xpu_kernels import cli
        import xpu_kernels

        with mock.patch("xpu_kernels.cli._build", return_value=0) as mocked_build:
            self.assertEqual(cli.main(["build", "--backend", "npu", "--operator", "gemm_syrk"]), 0)
            mocked_build.assert_called_once_with("npu", False)

        h2d_counter = [0]
        values, ref, actual = _synthetic_case("gemm_syrk", h2d_counter)
        fake_npu = _FakeNpuModule([])
        workload_mod = SimpleNamespace(case=lambda: (values, ref))
        stdout = io.StringIO()
        with (
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch("xpu_kernels.environment.require_device", return_value=None),
            mock.patch.object(xpu_kernels, "gemm_syrk", return_value=actual),
            mock.patch(
                "xpu_kernels._training_workload.import_module",
                side_effect=lambda name, package=None: (
                    xpu_kernels if name == "xpu_kernels" else workload_mod
                ),
            ),
            mock.patch("sys.stdout", stdout),
        ):
            self.assertEqual(cli.main(["test", "--device", "npu", "--operator", "gemm_syrk"]), 0)
        self.assertIn("passed a non-default-stream smoke check only", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
