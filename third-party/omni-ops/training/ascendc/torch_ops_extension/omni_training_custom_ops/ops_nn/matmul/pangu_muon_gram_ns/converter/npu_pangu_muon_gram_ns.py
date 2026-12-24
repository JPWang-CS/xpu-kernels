# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Register PanguMuonGramNs lowering when TorchAir is used."""

import math

import torch
from torchair import register_fx_node_ge_converter
from torchair.ge import Const, DataType, attr, custom_op


def _transpose_last2(x, rank):
    perm = list(range(rank))
    perm[-2], perm[-1] = perm[-1], perm[-2]
    return custom_op(
        "Transpose", inputs={"x": x, "perm": Const(perm, dtype=DataType.DT_INT32)}, attrs={}, outputs=["y"]
    )


def _reshape(x, shape):
    return custom_op(
        "Reshape",
        inputs={"x": x, "shape": Const(list(shape), dtype=DataType.DT_INT64)},
        attrs={"axis": attr.Int(0), "num_axes": attr.Int(-1)},
        outputs=["y"],
    )


@register_fx_node_ge_converter(torch.ops.custom.npu_pangu_muon_gram_ns.default)
def convert_npu_pangu_muon_gram_ns(g, *, meta_outputs=None):
    shape = getattr(g, "symsize", None)
    if shape is None and meta_outputs is not None:
        shape = meta_outputs.size
        if callable(shape):
            shape = shape()
    if shape is None or not 2 <= len(shape) <= 8 or not all(isinstance(dim, int) and dim > 0 for dim in shape):
        raise ValueError("PanguMuonGramNs TorchAir converter requires a static input shape")
    rank = len(shape)
    rows, cols = shape[-2:]
    is_wide = rows < cols
    m, k = sorted((rows, cols))
    batch = math.prod(shape[:-2])

    g_work = _transpose_last2(g, rank) if is_wide else g
    g_phys = g_work if rank == 3 else _reshape(g_work, (batch, k, m))

    y_phys = custom_op("PanguMuonGramNs", inputs={"g": g_phys}, attrs={}, outputs=["y"])

    if is_wide:
        y_phys = _transpose_last2(y_phys, 3)
    return y_phys if rank == 3 else _reshape(y_phys, shape)
