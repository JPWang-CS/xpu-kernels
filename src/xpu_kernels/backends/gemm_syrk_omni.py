"""Ascend 950 backend for gemm_syrk."""
from ._omni import invoke


def gemm_syrk_npu(*args, **kwargs):
    return invoke("gemm_syrk", *args, **kwargs)
