"""Device smoke checks for DeepJIT training operators."""
from importlib import import_module

OPERATORS = ("gemm_syrk", "muon_gram_ns", "engram_mhc", "engram_mhc_backward", "grouped_matmul_activation_quant")


def run_cli(api, args):
    import torch
    from .environment import require_device
    if args.command == "build":
        from .cli import _build
        if args.backend != "npu":
            raise ValueError("select --backend npu")
        return _build("npu", args.force)
    if args.device != "npu" or getattr(args, "implementation", None) not in (None, "auto", "optimized"):
        raise ValueError("select NPU and the default DeepJIT implementation")
    if args.command not in ("example", "test"):
        raise RuntimeError("performance collection requires device validation first")
    if getattr(args, "shape", None):
        raise ValueError("the smoke workload uses fixed shapes")
    require_device("npu")
    fn = getattr(import_module("xpu_kernels"), api)
    workload = import_module(f".{api}_workload", __package__)
    values, expected = workload.case()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        actual = fn(*(x.to("npu") for x in values))
    stream.synchronize()
    outputs = actual if isinstance(actual, tuple) else (actual,)
    refs = expected if isinstance(expected, tuple) else (expected,)
    if len(outputs) != len(refs):
        raise AssertionError("unexpected output count")
    for i, (out, ref) in enumerate(zip(outputs, refs)):
        if out.device.type != "npu" or out.shape != ref.shape:
            raise AssertionError(f"unexpected output {i} device or shape")
        torch.testing.assert_close(out.detach().cpu().double(), ref.double(), rtol=0.05, atol=0.02)
    print(f"{api}: {len(outputs)} outputs passed a non-default-stream smoke check only")
    return 0
