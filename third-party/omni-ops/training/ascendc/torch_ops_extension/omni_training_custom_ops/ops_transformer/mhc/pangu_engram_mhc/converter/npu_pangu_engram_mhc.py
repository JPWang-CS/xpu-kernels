#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License for the specific language governing permissions and limitations under the License.

from typing import Any, Optional

import torch
import torchair
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor
from torchair.ge import attr


@register_fx_node_ge_converter(torch.ops.custom.npu_pangu_engram_mhc.default)
def convert_npu_pangu_engram_mhc(
    residual_in: Tensor,
    h_out: Tensor,
    h_post: Tensor,
    h_res: Tensor,
    memory: Tensor,
    key_weights: Tensor,
    value_weights: Tensor,
    key_gamma: Tensor,
    query_gamma: Tensor,
    post_gamma: Tensor,
    block_post_gamma: Optional[Tensor] = None,
    epsilon: float = 1e-6,
    *,
    meta_outputs: Any = None,
):
    if epsilon != 1e-6:
        raise ValueError("PanguEngramMhc requires epsilon=1e-6")
    return torchair.ge.custom_op(
        "PanguEngramMhc",
        inputs={
            "residual_in": residual_in,
            "h_out": h_out,
            "h_post": h_post,
            "h_res": h_res,
            "memory": memory,
            "key_weights": key_weights,
            "value_weights": value_weights,
            "key_gamma": key_gamma,
            "query_gamma": query_gamma,
            "post_gamma": post_gamma,
            "block_post_gamma": block_post_gamma,
        },
        attrs={"epsilon": attr.Float(epsilon)},
        outputs=[
            "residual_out",
        ],
    )
