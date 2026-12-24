"""Lazy bridge to registered Omni training operators on Ascend."""
from importlib import import_module


def resolve(api):
    import torch
    try:
        import_module("omni_training_custom_ops")
        return getattr(torch.ops.custom, "npu_pangu_" + api)
    except (ImportError, AttributeError, OSError) as exc:
        raise RuntimeError(
            f"{api} requires the matching Omni Ascend 950 custom operator package "
            f"and torch extension with custom::npu_pangu_{api}"
        ) from exc


def invoke(api, *args, **kwargs):
    import torch
    tensors = [v for v in (*args, *kwargs.values()) if isinstance(v, torch.Tensor)]
    device = tensors[0].device
    if device.type != "npu" or any(t.device != device for t in tensors):
        raise ValueError(f"{api} requires tensors on one NPU")
    with torch.npu.device(device):
        if not torch.npu.get_device_name(device.index).startswith("Ascend950"):
            raise RuntimeError(f"{api} requires Ascend 950")
        return resolve(api)(*args, **kwargs)
