"""Adaptive five-step Muon orthogonalization."""
def muon_gram_ns(g):
    """Apply the adaptive Gram-NS operator independently over the last two axes."""
    import math
    import torch
    from .backends.muon_gram_ns_ascend import muon_gram_ns_npu
    if g.dtype != torch.bfloat16 or not 2 <= g.ndim <= 8:
        raise ValueError("g must be BF16 with rank 2 to 8")
    if not 1 <= math.prod(g.shape[:-2]) <= 65535:
        raise ValueError("batch product must be in [1, 65535]")
    if any(not 64 <= n <= 65408 or n % 64 for n in g.shape[-2:]):
        raise ValueError("matrix dimensions must be multiples of 64 in [64, 65408]")
    return muon_gram_ns_npu(g)
