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


@register_fx_node_ge_converter(torch.ops.custom.npu_pangu_engram_mhc_backward.default)
def convert_npu_pangu_engram_mhc_backward(
    x: Tensor,
    h_out: Tensor,
    h_post: Tensor,
    h_res: Tensor,
    memory: Tensor,
    key_weights: Tensor,
    value_weights: Tensor,
    key_gamma: Tensor,
    query_gamma: Tensor,
    post_gamma: Tensor,
    dy: Tensor,
    hidden: Tensor,
    score: Tensor,
    gate: Tensor,
    key: Tensor,
    value: Tensor,
    mixed: Tensor,
    delta: Tensor,
    block_post_gamma: Optional[Tensor] = None,
    *,
    meta_outputs: Any = None,
):
    return torchair.ge.custom_op(
        "PanguEngramMhcBackward",
        inputs={
            "x": x,
            "h_out": h_out,
            "h_post": h_post,
            "h_res": h_res,
            "memory": memory,
            "key_weights": key_weights,
            "value_weights": value_weights,
            "key_gamma": key_gamma,
            "query_gamma": query_gamma,
            "post_gamma": post_gamma,
            "dy": dy,
            "hidden": hidden,
            "score": score,
            "gate": gate,
            "key": key,
            "value": value,
            "mixed": mixed,
            "delta": delta,
            "block_post_gamma": block_post_gamma,
        },
        attrs={},
        outputs=[
            "dx",
            "d_h_out",
            "d_h_post",
            "d_h_res",
            "d_memory",
            "d_key_weights",
            "d_value_weights",
            "d_key_gamma",
            "d_query_gamma",
            "d_post_gamma",
            "d_block_post_gamma",
        ],
    )
