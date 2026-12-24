from ._training import prepare


def engram_mhc_backward_npu(*args):
    import torch
    with prepare(*args) as (ext, inputs):
        grads = [x.new_empty(x.shape, dtype=torch.bfloat16 if i in (4, 5, 6) else x.dtype)
                 for i, x in enumerate(inputs[:10])]
        grads.append(inputs[0].new_empty((0,) if args[-1] is None else args[-1].shape, dtype=torch.float32))
        return tuple(ext.engram_mhc_backward(inputs, grads))
