/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#include <cstddef>
#include <cstdint>

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/shape.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t INPUT_MATRIX_INDEX = 0;
constexpr size_t OUTPUT_INDEX = 0;
constexpr size_t TRANSPOSE_ATTRIBUTE_INDEX = 0;
constexpr int64_t MATRIX_RANK = 2;
constexpr int64_t BATCHED_MATRIX_RANK = 3;
constexpr int64_t UNKNOWN_RANK = -2;
constexpr int64_t UNKNOWN_DIMENSION = -1;

bool IsUnknownRank(const gert::Shape& shape) { return shape.GetDimNum() == 1 && shape.GetDim(0) == UNKNOWN_RANK; }

bool HasValidDimensions(const gert::Shape& shape, const char* nodeName)
{
    for (size_t dimension = 0; dimension < shape.GetDimNum(); ++dimension) {
        if (shape.GetDim(dimension) < UNKNOWN_DIMENSION) {
            OP_LOGE(nodeName, "PanguGemmSyrk expected dimension %zu >= -1, actual value=%ld.", dimension,
                    shape.GetDim(dimension));
            return false;
        }
    }
    return true;
}

ge::graphStatus InferShapePanguGemmSyrk(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* inputShape = context->GetInputShape(INPUT_MATRIX_INDEX);
    auto* outputShape = context->GetOutputShape(OUTPUT_INDEX);
    const auto* attributes = context->GetAttrs();
    if (inputShape == nullptr || outputShape == nullptr || attributes == nullptr) {
        OP_LOGE(context->GetNodeName(),
                "PanguGemmSyrk expected input shape, output shape and attrs, actual input=%s output=%s attrs=%s.",
                inputShape ? "set" : "null", outputShape ? "set" : "null", attributes ? "set" : "null");
        return ge::GRAPH_FAILED;
    }
    const auto* transposeA = attributes->GetAttrPointer<bool>(TRANSPOSE_ATTRIBUTE_INDEX);
    if (transposeA == nullptr) {
        OP_LOGE(context->GetNodeName(), "PanguGemmSyrk expected transpose_a, actual attribute is missing.");
        return ge::GRAPH_FAILED;
    }
    if (IsUnknownRank(*inputShape)) {
        outputShape->SetDimNum(1);
        outputShape->SetDim(0, UNKNOWN_RANK);
        return ge::GRAPH_SUCCESS;
    }
    const auto rank = inputShape->GetDimNum();
    if (rank != MATRIX_RANK && rank != BATCHED_MATRIX_RANK) {
        OP_LOGE(context->GetNodeName(), "PanguGemmSyrk expected rank 2 or 3, actual rank=%zu.",
                static_cast<size_t>(rank));
        return ge::GRAPH_FAILED;
    }
    if (!HasValidDimensions(*inputShape, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }
    outputShape->SetDimNum(rank);
    if (rank == BATCHED_MATRIX_RANK) {
        outputShape->SetDim(0, inputShape->GetDim(0));
    }
    const auto rowDimension = rank - (*transposeA ? 1 : MATRIX_RANK);
    const auto outputRows = inputShape->GetDim(rowDimension);
    outputShape->SetDim(rank - MATRIX_RANK, outputRows);
    outputShape->SetDim(rank - 1, outputRows);
    return ge::GRAPH_SUCCESS;
}

bool IsSupportedDataType(ge::DataType dataType)
{
    return dataType == ge::DT_BF16 || dataType == ge::DT_FLOAT16 || dataType == ge::DT_FLOAT;
}

ge::graphStatus InferDataTypePanguGemmSyrk(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dataType = context->GetInputDataType(INPUT_MATRIX_INDEX);
    if (!IsSupportedDataType(dataType)) {
        OP_LOGE("PanguGemmSyrk", "PanguGemmSyrk expected BF16, FLOAT16 or FLOAT, actual dtype=%d.",
                static_cast<int32_t>(dataType));
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_INDEX, dataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(PanguGemmSyrk).InferShape(InferShapePanguGemmSyrk).InferDataType(InferDataTypePanguGemmSyrk);
} // namespace ops
