"""Scaled, full-storage symmetric rank-k product."""
def gemm_syrk(a, *, c=None, alpha=1.0, beta=0.0, transpose_a=False):
    """Compute alpha * (a @ a.mT) + beta * c, optionally transposing a first."""
    import torch
    from .backends.gemm_syrk_ascend import gemm_syrk_npu
    if a.ndim not in (2, 3) or a.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("a must be a rank-2 or rank-3 FP16, BF16 or FP32 tensor")
    if not isinstance(transpose_a, bool):
        raise TypeError("transpose_a must be a bool")
    m = a.shape[-1 if transpose_a else -2]
    if beta != 0 and c is None:
        raise ValueError("beta != 0 requires c")
    if c is not None and (c.shape != (*a.shape[:-2], m, m) or c.dtype != a.dtype):
        raise ValueError("c must have the full output shape and dtype of a")
    return gemm_syrk_npu(a, c=c, alpha=alpha, beta=beta, transpose_a=transpose_a)
