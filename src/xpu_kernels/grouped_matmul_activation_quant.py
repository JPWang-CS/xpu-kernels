"""Grouped MXFP8 GEMM with GeLU and dynamic MXFP8 output."""


def grouped_matmul_activation_quant(x, group_list, weight, weight_scale, x_scale):
    """Consume cumulative row endpoints and physical NZ weights. Return (y, y_scale)."""
    import torch
    from .backends.grouped_matmul_activation_quant_ascend import grouped_matmul_activation_quant_npu
    if x.ndim != 2 or weight.ndim != 5 or group_list.ndim != 1:
        raise ValueError("expected matrix x, NZ weights and 1-D group_list")
    m, k = x.shape
    e, n = group_list.numel(), weight.shape[1] * 32
    if not 1 <= e <= 1024 or min(k, n) < 256 or k % 256 or n % 256:
        raise ValueError("require 1..1024 groups and K,N positive multiples of 256")
    if (weight.shape != (e, n // 32, k // 16, 16, 32) or
            weight_scale.shape != (e, k // 64, n, 2) or x_scale.shape != (m, k // 64, 2)):
        raise ValueError("inconsistent NZ weight or MX scale shapes")
    if (x.dtype != torch.float8_e4m3fn or weight.dtype != x.dtype or group_list.dtype != torch.int64
            or weight_scale.dtype != torch.uint8 or x_scale.dtype != torch.uint8):
        raise ValueError("expected E4M3FN data, int64 endpoints and uint8 E8M0 scales")
    ends = group_list.tolist()
    if ends[-1] != m or any(a > b for a, b in zip([0] + ends, ends)):
        raise ValueError("group_list must be nondecreasing cumulative endpoints ending at M")
    return grouped_matmul_activation_quant_npu(x, group_list, weight, weight_scale, x_scale)
