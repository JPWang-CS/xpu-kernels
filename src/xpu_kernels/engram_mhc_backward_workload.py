from .engram_mhc_workload import inputs
from .engram_mhc_golden import _forward
from .engram_mhc_backward_golden import engram_mhc_backward_golden


def case():
    import torch
    args = inputs(256, 256, 256)
    _, caches = _forward(*(x.float() for x in args))
    dy = torch.ones_like(args[0]) / 256
    values = (*args, dy, *(t if i in (1, 2) else t.bfloat16() for i, t in enumerate(caches)))
    return values, engram_mhc_backward_golden(*values)


def additional_cases():
    import torch
    args = list(inputs(256, 256, 256))
    rng = torch.Generator().manual_seed(73)
    args[0] = (0.5 + torch.rand(args[0].shape, generator=rng)).bfloat16()
    args[2] = torch.rand(args[2].shape, generator=rng)
    _, caches = _forward(*(x.float() for x in args))
    dy = (torch.rand(args[0].shape, generator=rng) / 256).bfloat16()
    values = (*args, dy, *(t if i in (1, 2) else t.bfloat16() for i, t in enumerate(caches)))
    yield "varying_tokens_and_dy", values, engram_mhc_backward_golden(*values)
