"""Explicit backward consuming saved training intermediates."""
from .engram_mhc import _validate


def engram_mhc_backward(x, h_out, h_post, h_res, memory, key_weights, value_weights,
                        key_gamma, query_gamma, post_gamma, dy, hidden, score, gate,
                        key, value, mixed, delta, block_post_gamma=None):
    """Return eleven gradients, including an empty last tensor when 4H norm is bypassed."""
    import torch
    from .backends.engram_mhc_backward_ascend import engram_mhc_backward_npu
    args = (x, h_out, h_post, h_res, memory, key_weights, value_weights,
            key_gamma, query_gamma, post_gamma)
    _validate(args, block_post_gamma, backward=True)
    caches = (dy, hidden, score, gate, key, value, mixed, delta)
    for tensor, like in zip(caches, (x, x, h_post, h_post, x, h_out, x, x)):
        if tensor.shape != like.shape:
            raise ValueError("invalid Engram gradient or cache shape")
    mixed_dtype = torch.float32 if block_post_gamma is not None else x.dtype
    if any(a.dtype != dt for a, dt in zip(caches, (x.dtype, x.dtype, h_post.dtype, h_post.dtype,
                                                   x.dtype, x.dtype, mixed_dtype, x.dtype))):
        raise ValueError("invalid Engram gradient or cache dtype")
    return engram_mhc_backward_npu(*args, *caches, block_post_gamma)
