/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kRequiredGrads = 10;
constexpr size_t kBlockGamma = 18;
constexpr size_t kFirstProjection = 4;
constexpr size_t kLastProjection = 6;

ge::graphStatus InferShapeForPanguEngramMhcBackward(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < kRequiredGrads; ++i) {
        const auto* input = context->GetInputShape(i);
        auto* output = context->GetOutputShape(i);
        if (input == nullptr || output == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *output = *input;
    }
    const auto* gamma = context->GetOptionalInputShape(kBlockGamma);
    auto* grad = context->GetOutputShape(kRequiredGrads);
    if (grad == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (gamma != nullptr) {
        *grad = *gamma;
    } else {
        grad->SetDimNum(1);
        grad->SetDim(0, 0);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDtypeForPanguEngramMhcBackward(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < kRequiredGrads; ++i) {
        // Even with FP8 inputs, the optimizer consumes BF16 projection gradients.
        const auto type = (i >= kFirstProjection && i <= kLastProjection) ? ge::DT_BF16 : context->GetInputDataType(i);
        if (context->SetOutputDataType(i, type) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return context->SetOutputDataType(kRequiredGrads, ge::DT_FLOAT);
}
} // namespace

IMPL_OP_INFERSHAPE(PanguEngramMhcBackward)
    .InferShape(InferShapeForPanguEngramMhcBackward)
    .InferDataType(InferDtypeForPanguEngramMhcBackward);
} // namespace ops
