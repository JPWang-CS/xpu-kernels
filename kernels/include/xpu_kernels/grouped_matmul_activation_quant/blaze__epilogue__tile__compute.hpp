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
 * \file compute.h
 * \brief Architecture dispatcher for Epilogue Tile compute operations.
 */
#pragma once

#if defined(__NPU_ARCH__)
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__confidence_head_fused.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__dequant.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__gelu.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__initialize_empty_softmax.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__mx_quant.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__process_shared_input.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__reduce_square.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__rms_softmax.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__sigmoid.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__tile__arch35__swish.hpp>
#endif
