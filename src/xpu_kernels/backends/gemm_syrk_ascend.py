from ._training import prepare


def gemm_syrk_npu(a, *, c, alpha, beta, transpose_a):
    m = a.shape[-1 if transpose_a else -2]
    with prepare(a, c) as (ext, inputs):
        y = a.new_empty((*a.shape[:-2], m, m))
        return ext.gemm_syrk(inputs, [y], alpha, beta, transpose_a)[0]
