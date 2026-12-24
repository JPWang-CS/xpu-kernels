"""Collect independent Ascend kernel traces for the public fixed-shape matrix."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import shutil
import subprocess
import sys

from ._training_workload import OPERATORS, _check_outputs
from ._moe_workload import inputs as moe_inputs
from .bench import _cann_version, _tolerances
from .environment import require_device

MOE = ("fused_quant_payload", "fused_send_slots", "fused_owner_combine")
APIS = ("rms_norm", *MOE, *OPERATORS)
WARMUP = 20
SAMPLES = 20


# Distinct [batch, rows, reduction] shapes. The two 3584-wide FC paths coincide.
SYRK_SHAPES = (
    (5, 2304, 7168), (5, 4608, 7168), (5, 4608, 4608),
    (1, 6144, 7168), (1, 7168, 7168), (1, 7168, 32256),
    (5, 1792, 3584), (5, 3584, 3584), (1, 3584, 3840),
    (1, 3584, 3584), (1, 3584, 32256),
)


def model_cases(api):
    import torch
    rng = torch.Generator().manual_seed(73)
    if api == "gemm_syrk":
        for shape in SYRK_SHAPES:
            # Signed dense entries give exact partial sums even at K=32256.
            a = torch.randint(0, 2, shape, generator=rng, dtype=torch.int8).mul_(2).sub_(1).bfloat16()
            expected = torch.empty((*shape[:2], shape[1]), dtype=torch.bfloat16)
            for i, matrix in enumerate(a):
                ref = matrix.double()
                expected[i] = ref @ ref.T
                del ref
            yield (a,), expected
    elif api == "muon_gram_ns":
        from .muon_gram_ns_golden import muon_gram_ns_golden
        for shape in ((1792, 3584), (2304, 7168), (3584, 3584)):
            x = torch.randn(shape, generator=rng).bfloat16()
            yield (x,), muon_gram_ns_golden(x)
    elif api == "engram_mhc_backward":
        from .engram_mhc_workload import inputs
        from .engram_mhc_golden import _forward
        from .engram_mhc_backward_golden import engram_mhc_backward_golden
        args = inputs(1024, 3584, 3840)
        _, saved = _forward(*(v.float() for v in args))
        values = (*args, torch.ones_like(args[0]) / 3584,
                  *(v if i in (1, 2) else v.bfloat16() for i, v in enumerate(saved)))
        yield values, engram_mhc_backward_golden(*values)
    elif api == "grouped_matmul_activation_quant":
        from .grouped_matmul_activation_quant_golden import grouped_matmul_activation_quant_golden
        for m, k, n in ((4096, 3584, 3584), (4096, 7168, 4608)):
            args = (torch.ones(m, k).to(torch.float8_e4m3fn), torch.tensor([m // 2, m]),
                    torch.ones(2, n // 32, k // 16, 16, 32).to(torch.float8_e4m3fn),
                    torch.full((2, k // 64, n, 2), 127, dtype=torch.uint8),
                    torch.full((m, k // 64, 2), 127, dtype=torch.uint8))
            yield args, grouped_matmul_activation_quant_golden(*args)
    else:
        raise ValueError("no model matrix for this operator")


def cases(api):
    import torch
    if api == "rms_norm":
        from .rms_norm_golden import rms_norm_golden
        rng = torch.Generator().manual_seed(41)
        for m in (2048, 4096):
            x = torch.randn(m, 20480, generator=rng).bfloat16()
            w = torch.randn(20480, generator=rng).bfloat16()
            yield (x, w), rms_norm_golden(x, w)
    elif api in MOE:
        args = moe_inputs(api, "cpu")
        ref = getattr(import_module(f".{api}_golden", __package__), f"{api}_golden")
        yield args, ref(*args)
    else:
        workload = import_module(f".{api}_workload", __package__)
        yield workload.case()
        if api in ("gemm_syrk", "muon_gram_ns"):
            for _, values, expected in workload.additional_cases():
                yield values, expected
        elif api == "engram_mhc":
            from .engram_mhc_golden import engram_mhc_golden
            for rows in (2048, 4096):
                args = workload.inputs(rows, 3584, 3840)
                small = [x[:1] for x in args[:4]] + [args[4][:1, :1], args[5][:, :1], args[6][:1], *args[7:]]
                yield args, engram_mhc_golden(*small).expand_as(args[0])
        elif api == "engram_mhc_backward":
            from .engram_mhc_workload import inputs
            from .engram_mhc_golden import _forward
            from .engram_mhc_backward_golden import engram_mhc_backward_golden
            args = inputs(512, 512, 512)
            _, saved = _forward(*(v.float() for v in args))
            values = (*args, torch.ones_like(args[0]) / 512,
                      *(v if i in (1, 2) else v.bfloat16() for i, v in enumerate(saved)))
            yield values, engram_mhc_backward_golden(*values)
        elif api == "grouped_matmul_activation_quant":
            from .grouped_matmul_activation_quant_golden import grouped_matmul_activation_quant_golden
            for m, k, n in ((512, 512, 512), (1024, 1024, 1024)):
                args = (torch.ones(m, k).to(torch.float8_e4m3fn), torch.tensor([m // 2, m]),
                        torch.ones(2, n // 32, k // 16, 16, 32).to(torch.float8_e4m3fn),
                        torch.full((2, k // 64, n, 2), 127, dtype=torch.uint8),
                        torch.full((m, k // 64, 2), 127, dtype=torch.uint8))
                yield args, grouped_matmul_activation_quant_golden(*args)


def check(api, actual, expected):
    import torch
    if api in OPERATORS:
        return _check_outputs(api, actual, expected)
    outputs = actual if isinstance(actual, tuple) else (actual,)
    refs = expected if isinstance(expected, tuple) else (expected,)
    if len(outputs) != len(refs):
        raise ValueError("output count mismatch")
    errors = []
    for a, b in zip(outputs, refs):
        if a.device.type != "npu":
            raise ValueError("unexpected CPU result")
        rtol, atol = _tolerances(torch, b.dtype) if api == "rms_norm" else (0, 0)
        host = a.cpu()
        torch.testing.assert_close(host, b, rtol=rtol, atol=atol)
        errors.append(dict(max_abs_error=(host.float()-b.float()).abs().max().item(), rtol=rtol, atol=atol))
    return errors


def capture(api, output, paired, model):
    import torch
    import torch_npu
    optimized = getattr(import_module("xpu_kernels"), api)
    marker = torch.ones(256, device="npu") if paired else None
    with torch.no_grad(), (output / "cases.jsonl").open("x", encoding="utf-8") as f:
        warmup, samples = (4, 50) if model and api == "gemm_syrk" else (WARMUP, SAMPLES)
        for values, expected in (model_cases(api) if model else cases(api)):
            device_args = tuple(v.to("npu") if isinstance(v, torch.Tensor) else v for v in values)
            methods = ("native", "optimized") if api == "rms_norm" else ("optimized",)
            reference = "native" if api == "grouped_matmul_activation_quant" else "torch"
            for impl in ((reference, "optimized") if paired else methods):
                args, fn = device_args, optimized
                if paired and impl == reference:
                    module = import_module("._profile_baselines", __package__)
                    fn = getattr(module, api)
                    if api == "grouped_matmul_activation_quant":
                        args = module.prepare_grouped_native(values, device_args)
                kw = {"implementation": impl} if api == "rms_norm" else {}
                errors = check(api, fn(*args, **kw), expected)
                torch.npu.synchronize()
                for _ in range(warmup):
                    fn(*args, **kw)
                torch.npu.synchronize()
                if paired:
                    marker.sin_()
                for _ in range(samples):
                    fn(*args, **kw)
                    if paired:
                        marker.sin_()
                torch.npu.synchronize()
                row = dict(operator=api, implementation=impl, device="npu",
                           hardware=torch.npu.get_device_name(torch.npu.current_device()),
                           dtype=str(args[0].dtype).removeprefix("torch."), shape=list(args[0].shape),
                           inputs=[list(v.shape) for v in values if isinstance(v, torch.Tensor)],
                           torch=torch.__version__, runtime=dict(cann=_cann_version(), torch_npu=torch_npu.__version__),
                           correctness=dict(status="PASS", scope="fixed input", outputs=errors),
                           warmup_iterations=warmup, measured_iterations=samples)
                if paired and impl == "native":
                    row["native_api"] = "cann_ops_transformer.grouped_matmul_activation_quant"
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print("PROFILE_OK", api, impl, row["shape"], flush=True)


def main():
    from .cli import _profile_command, _profile_subprocess_env
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=APIS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", action="store_true", help="Use network-size inputs for paired profiling")
    parser.add_argument("--paired", action="store_true", help="Include matched native or composed baseline")
    parser.add_argument("--capture", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.model and (not args.paired or args.operator not in OPERATORS or args.operator == "engram_mhc"):
        parser.error("--model requires --paired and an operator with a model matrix")
    if args.paired and args.operator == "rms_norm":
        parser.error("RMSNorm already has a native baseline")
    if args.capture:
        require_device("npu")
        capture(args.operator, output, args.paired, args.model)
        (output / "capture.ok").touch(exist_ok=False)
        return
    binary = shutil.which("msprof")
    if not binary:
        raise RuntimeError("msprof missing from the active CANN environment")
    output.mkdir(parents=True, exist_ok=False)
    help_text = subprocess.run([binary, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True).stdout
    child = [sys.executable, "-m", "xpu_kernels.profile_matrix", "--capture",
             "--operator", args.operator, "--output", str(output)]
    if args.paired:
        child.append("--paired")
    if args.model:
        child.append("--model")
    command = _profile_command("msprof", binary, output, child, help_text)
    subprocess.run(command, check=True, env=_profile_subprocess_env())
    if not (output / "capture.ok").is_file():
        raise RuntimeError("msprof child did not finish correctness checks and sampling")
    if not (output / "cases.jsonl").is_file() or not list(output.rglob("op_summary*.csv")):
        raise RuntimeError("missing workload evidence or op_summary")


if __name__ == "__main__":
    main()
