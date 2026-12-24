/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file datamove.h
 * \brief Architecture-specific data movement primitives for tile-level tensors.
 */
#pragma once

#if defined(__NPU_ARCH__)
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__gemm__tile__arch35__copy_gm_to_l1.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__gemm__tile__arch35__copy_gm_to_ub.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__gemm__tile__arch35__copy_ub_to_l1.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__gemm__tile__arch35__copy_mx_scale.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__gemm__tile__arch35__copy_weight_ub_to_l1.hpp>
#endif
