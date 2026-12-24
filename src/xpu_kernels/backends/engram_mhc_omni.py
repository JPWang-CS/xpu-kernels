"""Ascend 950 backend for engram_mhc."""
from ._omni import invoke


def engram_mhc_npu(*args, **kwargs):
    return invoke("engram_mhc", *args, **kwargs)
