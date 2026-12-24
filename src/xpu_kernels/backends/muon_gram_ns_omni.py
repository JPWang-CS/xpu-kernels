"""Ascend 950 backend for muon_gram_ns."""
from ._omni import invoke


def muon_gram_ns_npu(*args, **kwargs):
    return invoke("muon_gram_ns", *args, **kwargs)
