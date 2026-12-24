from ._training import prepare


def engram_mhc_npu(*args):
    with prepare(*args) as (ext, inputs):
        return ext.engram_mhc(inputs, [inputs[0].new_empty(inputs[0].shape)])[0]
