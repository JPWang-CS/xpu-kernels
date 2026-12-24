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

static ge::graphStatus InferShapeForPanguEngramMhc(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = *input;
    if (shape.GetDimNum() != 3U && shape.GetDimNum() != 4U) {
        return ge::GRAPH_FAILED;
    }
    const int64_t streamDim = shape.GetDim(shape.GetDimNum() - 2U);
    if (streamDim > 0 && streamDim != 4) {
        return ge::GRAPH_FAILED;
    }
    *output = shape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForPanguEngramMhc(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}

IMPL_OP_INFERSHAPE(PanguEngramMhc)
    .InferShape(InferShapeForPanguEngramMhc)
    .InferDataType(InferDataTypeForPanguEngramMhc);

} // namespace ops
