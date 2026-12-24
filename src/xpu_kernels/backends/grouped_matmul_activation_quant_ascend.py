from ._training import prepare


def grouped_matmul_activation_quant_npu(x, group_list, weight, weight_scale, x_scale):
    with prepare(x, group_list, weight, weight_scale, x_scale) as (ext, inputs):
        m, n = x.shape[0], weight.shape[1] * 32
        y = x.new_empty((m, n))
        scale = x_scale.new_empty((m, n // 64, 2))
        return tuple(ext.grouped_matmul_activation_quant(inputs, [y, scale]))
