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
