#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License for the specific language governing permissions and limitations under the License.

__all__ = ["npu_pangu_gemm_syrk"]

from typing import Optional

import torch


def npu_pangu_gemm_syrk(
    a: torch.Tensor,
    *,
    c: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    transpose_a: bool = False,
    fill_mode: str = "full",
    assume_symmetric_a: bool = False,
    inplace_add: bool = False,
) -> torch.Tensor:
    """Compute a full Gram matrix with an optional residual update."""
    options = {
        "alpha": alpha,
        "beta": beta,
        "transpose_a": transpose_a,
        "fill_mode": fill_mode,
        "assume_symmetric_a": assume_symmetric_a,
    }
    if not inplace_add:
        return torch.ops.custom.npu_pangu_gemm_syrk(a, c=c, **options)
    if c is None:
        raise ValueError("inplace_add requires c")
    torch.ops.custom.npu_pangu_gemm_syrk_inplace_(a, c, **options)
    return c
