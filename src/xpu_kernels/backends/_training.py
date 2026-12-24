"""Shared dispatch for explicit Ascend 950 kernels."""
from contextlib import contextmanager

from ._ascend import _load_extension


@contextmanager
def prepare(*args):
    import torch
    device = args[0].device
    tensors = [x for x in args if x is not None]
    if device.type != "npu" or any(x.device != device for x in tensors):
        raise ValueError("all tensors must be on one NPU")
    with torch.npu.device(device):
        if not torch.npu.get_device_name(device.index).startswith("Ascend950"):
            raise RuntimeError("requires Ascend 950")
        yield _load_extension(), [x.contiguous() for x in tensors]
