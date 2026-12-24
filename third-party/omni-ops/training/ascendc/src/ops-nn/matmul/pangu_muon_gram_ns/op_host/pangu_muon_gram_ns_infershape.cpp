/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {

ge::graphStatus InferShapePanguMuonGramNs(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PanguMuonGramNs", "InferShape context is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const auto* gShape = context->GetInputShape(0);
    auto* yShape = context->GetOutputShape(0);
    if (gShape == nullptr || yShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "InferShape input or output shape is nullptr.");
        return ge::GRAPH_FAILED;
    }
    *yShape = *gShape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypePanguMuonGramNs(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PanguMuonGramNs", "InferDataType context is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const auto status = context->SetOutputDataType(0, context->GetInputDataType(0));
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set output y dtype, status=%d.", static_cast<int>(status));
        return status;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_INFERSHAPE(PanguMuonGramNs).InferShape(InferShapePanguMuonGramNs).InferDataType(InferDataTypePanguMuonGramNs);

} // namespace ops
