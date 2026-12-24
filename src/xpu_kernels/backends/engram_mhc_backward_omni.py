"""Ascend 950 backend for engram_mhc_backward."""
from ._omni import invoke


def engram_mhc_backward_npu(*args, **kwargs):
    return invoke("engram_mhc_backward", *args, **kwargs)
