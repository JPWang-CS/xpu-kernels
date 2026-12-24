"""Device smoke checks and NPU event benchmarks for DeepJIT training operators."""
from __future__ import annotations

from datetime import datetime, timezone
from importlib import import_module
import json
import math
from pathlib import Path
import platform
import statistics

OPERATORS = ("gemm_syrk", "muon_gram_ns", "engram_mhc", "engram_mhc_backward", "grouped_matmul_activation_quant")

_OUTPUT_NAMES = {
    "gemm_syrk": ("y",),
    "muon_gram_ns": ("y",),
    "engram_mhc": ("y",),
    "engram_mhc_backward": (
        "grad_x", "grad_h_out", "grad_h_post", "grad_h_res", "grad_memory",
        "grad_key_weights", "grad_value_weights", "grad_key_gamma",
        "grad_query_gamma", "grad_post_gamma", "grad_block_post_gamma",
    ),
    "grouped_matmul_activation_quant": ("y", "y_scale"),
}

_SMOKE_RTOL = 0.05
_SMOKE_ATOL = 0.02


def _dtype_name(dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _output_name(api: str, index: int) -> str:
    names = _OUTPUT_NAMES.get(api, ())
    return names[index] if index < len(names) else f"output_{index}"


def _check_outputs(api: str, actual, expected) -> list[dict]:
    import torch

    outputs = actual if isinstance(actual, tuple) else (actual,)
    refs = expected if isinstance(expected, tuple) else (expected,)
    if len(outputs) != len(refs):
        raise AssertionError(f"{api}: unexpected output count {len(outputs)} != {len(refs)}")

    errors = []
    for i, (out, ref) in enumerate(zip(outputs, refs)):
        name = _output_name(api, i)
        if out.device.type != "npu":
            raise AssertionError(f"{api} output {i} ({name}) expected device 'npu', got {out.device.type!r}")
        if tuple(out.shape) != tuple(ref.shape):
            raise AssertionError(
                f"{api} output {i} ({name}) shape mismatch: got {tuple(out.shape)}, expected {tuple(ref.shape)}"
            )
        out_dtype = _dtype_name(out.dtype)
        ref_dtype = _dtype_name(ref.dtype)
        numel = int(out.numel())
        if ref.dtype == torch.uint8:
            if out.dtype != torch.uint8:
                raise AssertionError(
                    f"{api} output {i} ({name}) expected uint8 scale bytes, got {out_dtype}"
                )
            out_cpu = out.detach().cpu()
            ref_cpu = ref.detach().cpu()
            exact = bool(torch.equal(out_cpu, ref_cpu))
            mismatched = 0 if numel == 0 else int((out_cpu != ref_cpu).sum().item())
            max_byte_diff = 0 if numel == 0 else int((out_cpu.to(torch.int16) - ref_cpu.to(torch.int16)).abs().max().item())
            print(
                f"ACCURACY {api} output[{i}]={name} shape={list(out.shape)} dtype={out_dtype} "
                f"ref_dtype={ref_dtype} exact_byte_equal={exact} mismatched_bytes={mismatched} "
                f"max_byte_diff={max_byte_diff}",
                flush=True,
            )
            if not exact:
                raise AssertionError(
                    f"{api} output {i} ({name}) scale bytes mismatch: {mismatched}/{numel} bytes differ "
                    f"(max_byte_diff={max_byte_diff})"
                )
            errors.append({
                "index": i,
                "name": name,
                "shape": list(out.shape),
                "dtype": out_dtype,
                "reference_dtype": ref_dtype,
                "numel": numel,
                "all_finite": True,
                "check": "exact_bytes",
                "exact_byte_equal": True,
                "mismatched_bytes": 0,
                "max_abs_error": 0.0,
            })
            continue

        out_f64 = out.detach().cpu().double()
        ref_f64 = ref.detach().cpu().double()
        out_finite = True if numel == 0 else bool(torch.isfinite(out_f64).all().item())
        ref_finite = True if numel == 0 else bool(torch.isfinite(ref_f64).all().item())
        if numel == 0:
            max_abs = 0.0
            max_rel = 0.0
        elif out_finite and ref_finite:
            diff = (out_f64 - ref_f64).abs()
            max_abs = float(diff.max().item())
            denom = ref_f64.abs()
            max_rel = float(torch.where(denom > 0, diff / denom, torch.zeros_like(diff)).max().item())
        else:
            max_abs = float("nan")
            max_rel = float("nan")
        print(
            f"ACCURACY {api} output[{i}]={name} shape={list(out.shape)} dtype={out_dtype} "
            f"ref_dtype={ref_dtype} finite={out_finite and ref_finite} "
            f"max_abs={max_abs:.6g} max_rel={max_rel:.6g}",
            flush=True,
        )
        if not out_finite:
            raise AssertionError(f"{api} output {i} ({name}) contains non-finite values")
        if not ref_finite:
            raise AssertionError(f"{api} reference output {i} ({name}) contains non-finite values")
        torch.testing.assert_close(out_f64, ref_f64, rtol=_SMOKE_RTOL, atol=_SMOKE_ATOL)
        errors.append({
            "index": i,
            "name": name,
            "shape": list(out.shape),
            "dtype": out_dtype,
            "reference_dtype": ref_dtype,
            "numel": numel,
            "all_finite": True,
            "check": "allclose",
            "rtol": _SMOKE_RTOL,
            "atol": _SMOKE_ATOL,
            "max_abs_error": max_abs,
            "max_rel_error": max_rel,
        })
    return errors


def _benchmark(api: str, args) -> int:
    from .bench import _cann_version, _event_samples
    from .cli import _root
    from .environment import require_device

    if args.device != "npu":
        raise ValueError("select NPU and the default DeepJIT implementation")
    raw_impls = getattr(args, "implementations", None)
    if raw_impls is None:
        implementation = "auto"
    else:
        impls = [item.strip() for item in raw_impls.split(",") if item.strip()]
        if len(impls) != 1 or impls[0] not in ("auto", "optimized"):
            raise ValueError(
                "select a single DeepJIT implementation from ('auto', 'optimized'); no native baseline exists"
            )
        implementation = impls[0]
    if getattr(args, "native_reference", False):
        raise ValueError("no native baseline is implemented for this DeepJIT operator")
    if getattr(args, "shapes", None) or getattr(args, "shape", None):
        raise ValueError("the fixed-case workload uses fixed shapes")
    if args.batches < 1 or args.iterations_per_batch < 1 or args.warmup < 0:
        raise ValueError("--batches and --iterations-per-batch must be positive; --warmup must be non-negative")

    require_device("npu")
    import torch
    import torch_npu
    fn = getattr(import_module("xpu_kernels"), api)
    workload = import_module(f".{api}_workload", __package__)
    values, expected = workload.case()

    device_index = int(torch.npu.current_device())
    hardware = str(torch.npu.get_device_name(device_index))
    with torch.no_grad(), torch.npu.device(device_index):
        npu_values = tuple(x.to("npu") for x in values)
        check_stream = torch.npu.Stream()
        check_stream.wait_stream(torch.npu.current_stream(device_index))
        with torch.npu.stream(check_stream):
            actual = fn(*npu_values)
        check_stream.synchronize()
        output_errors = _check_outputs(api, actual, expected)
        del actual
        torch.npu.synchronize()

        timing_stream = torch.npu.current_stream(device_index)
        samples_ms = [
            float(sample)
            for sample in _event_samples(
                lambda: fn(*npu_values),
                torch.npu,
                timing_stream,
                args.warmup,
                args.batches,
                args.iterations_per_batch,
            )
        ]

    samples_us = [sample * 1000.0 for sample in samples_ms]
    if len(samples_us) != args.batches or not all(math.isfinite(us) and us > 0 for us in samples_us):
        raise ValueError("incomplete or invalid NPU Event samples")
    median_us = float(statistics.median(samples_us))
    median_ms = float(statistics.median(samples_ms))

    record = {
        "schema_version": 1,
        "record_kind": "deepjit_operator_smoke_bench",
        "operator": api,
        "implementation": implementation,
        "execution_path": "deepjit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": "npu",
        "device_index": device_index,
        "hardware": hardware,
        "shape": list(npu_values[0].shape),
        "dtype": _dtype_name(npu_values[0].dtype),
        "inputs": [
            {
                "index": i,
                "shape": list(tensor.shape),
                "dtype": _dtype_name(tensor.dtype),
                "device": tensor.device.type,
            }
            for i, tensor in enumerate(npu_values)
        ],
        "outputs": [
            {
                "index": entry["index"],
                "name": entry["name"],
                "shape": entry["shape"],
                "dtype": entry["dtype"],
            }
            for entry in output_errors
        ],
        "measurement_method": "torch.npu.Event.elapsed_time",
        "measurement_scope": "device_stream_elapsed_per_call",
        "execution_mode": "eager",
        "graph_capture": False,
        "input_residency": "resident_on_npu_before_warmup_and_timing",
        "output_allocation": "operator_allocates_outputs_per_call",
        "warmup_iterations": args.warmup,
        "batches": args.batches,
        "iterations_per_batch": args.iterations_per_batch,
        "latency_unit": "us",
        "latency_us_median": median_us,
        "latency_us_samples": samples_us,
        "latency_ms_median": median_ms,
        "latency_ms_samples": samples_ms,
        "correctness": {
            "status": "SMOKE_PASS",
            "scope": "single_fixed_case_non_default_stream_smoke_only",
            "full_precision_validated": False,
            "precision_21": "NOT_RUN",
            "stream": "non_default_npu_stream",
            "reference": f"xpu_kernels.{api}_workload.case -> xpu_kernels.{api}_golden.{api}_golden",
            "outputs": output_errors,
        },
        "native_baseline": {
            "status": "unavailable",
            "reason": "no matched native baseline is implemented for this standalone DeepJIT operator",
        },
        "baseline_best_ms": None,
        "speedup_vs_baseline": None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "runtime": {
            "torch_npu": getattr(torch_npu, "__version__", "unknown"),
            "cann_version": _cann_version(),
        },
    }

    output = getattr(args, "output", None)
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = Path("results") / "benchmarks" / f"{api}-npu-{stamp}.jsonl"
    else:
        output = Path(output)
    if not output.is_absolute():
        output = _root() / output
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(record, sort_keys=True)
    output.write_text(rendered + "\n", encoding="utf-8")
    print(f"BENCH {api} npu/{implementation} median={median_us:.3f} us saved={output}", flush=True)
    print(rendered, flush=True)
    return 0


def run_cli(api, args):
    import torch
    from .environment import require_device
    if args.command == "build":
        from .cli import _build
        if args.backend != "npu":
            raise ValueError("select --backend npu")
        if args.implementation not in (None, "auto", "optimized"):
            raise ValueError("training kernels support DeepJIT only")
        return _build("npu", args.force)
    if args.command == "bench":
        return _benchmark(api, args)
    if args.device != "npu" or getattr(args, "implementation", None) not in (None, "auto", "optimized"):
        raise ValueError("select NPU and the default DeepJIT implementation")
    if args.command not in ("example", "test"):
        raise RuntimeError("this operator supports build, example, test and bench")
    if getattr(args, "shape", None):
        raise ValueError("the smoke workload uses fixed shapes")
    require_device("npu")
    fn = getattr(import_module("xpu_kernels"), api)
    workload = import_module(f".{api}_workload", __package__)
    def validate(values, expected):
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            actual = fn(*(x.to("npu") for x in values))
        stream.synchronize()
        return _check_outputs(api, actual, expected)

    outputs = validate(*workload.case())
    print(f"{api}: {len(outputs)} outputs passed a non-default-stream smoke check only")
    if args.command == "test" and hasattr(workload, "additional_cases"):
        for label, values, expected in workload.additional_cases():
            print(f"CASE {api} {label}", flush=True)
            validate(values, expected)
            print(f"PASS {api} {label}", flush=True)
    return 0
