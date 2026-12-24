"""Four-stream mHC post update with gated memory projections."""
import math


def _validate(inputs, block_post_gamma, backward=False):
    import torch
    x, h_out, h_post, h_res, memory, kw, vw, kg, qg, pg = inputs
    if x.ndim not in (3, 4) or x.shape[-2] != 4:
        raise ValueError("expected [T,4,H] or [B,S,4,H]")
    prefix, h, k = x.shape[:-2], x.shape[-1], memory.shape[-1]
    t = math.prod(prefix)
    bf, fp = torch.bfloat16, torch.float32
    if memory.dtype not in (bf, torch.float8_e4m3fn):
        raise ValueError("memory must be BF16 or FP8 E4M3FN")
    if backward:
        if not 0 < h <= 7168 or any(n <= 0 or n % 256 for n in (t, h, k)):
            raise ValueError("T, H and K must be positive multiples of 256, H <= 7168")
    else:
        step = 1024 if h == 7168 and memory.dtype != bf else 256
        if (h, k) not in ((3584, 3840), (7168, 6144)) or not 1024 <= t <= 8192 or t % step:
            raise ValueError("unsupported Engram forward H, K or token count")
    if pg.dtype not in (bf, fp) or (not backward and pg.dtype != (fp if h == 3584 else bf)):
        raise ValueError("invalid post_gamma dtype")
    specs = [(x, (*prefix, 4, h), bf), (h_out, (*prefix, h), bf),
             (h_post, (*prefix, 4), fp), (h_res, (*prefix, 4, 4), fp),
             (memory, (*prefix, k), memory.dtype), (kw, (4, k, h), memory.dtype),
             (vw, (k, h), memory.dtype), (kg, (4, h), bf), (qg, (4, h), bf), (pg, (h,), pg.dtype)]
    if block_post_gamma is not None:
        specs.append((block_post_gamma, (4 * h,), fp))
    for i, (tensor, shape, dtype) in enumerate(specs):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Engram input {i} must have shape {shape} and dtype {dtype}")


def engram_mhc(residual_in, h_out, h_post, h_res, memory, key_weights, value_weights,
               key_gamma, query_gamma, post_gamma, block_post_gamma=None):
    """Return the updated BF16 residual. This forward-only entry saves no intermediates."""
    from .backends.engram_mhc_ascend import engram_mhc_npu
    args = (residual_in, h_out, h_post, h_res, memory, key_weights, value_weights,
            key_gamma, query_gamma, post_gamma)
    _validate(args, block_post_gamma)
    return engram_mhc_npu(*args, block_post_gamma)
