/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#include "aclnn_pangu_gemm_syrk.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "pangu_gemm_syrk.h"

namespace {
constexpr size_t MATRIX_RANK = 2;
constexpr size_t BATCHED_MATRIX_RANK = 3;

bool IsDenseFormat(const aclTensor* tensor)
{
    const auto format = tensor->GetStorageFormat();
    const auto rank = tensor->GetViewShape().GetDimNum();
    return format == op::Format::FORMAT_ND || (rank == BATCHED_MATRIX_RANK && format == op::Format::FORMAT_NCL);
}

bool IsSupportedScalar(const aclScalar* scalar, const char* name)
{
    if (!scalar) {
        return true;
    }
    const auto dtype = scalar->GetDataType();
    if (dtype == op::DataType::DT_BF16 || dtype == op::DataType::DT_FLOAT16 || dtype == op::DataType::DT_FLOAT) {
        return true;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s dtype %s is unsupported; expected BF16, FLOAT16 or FLOAT.", name,
            op::ToString(scalar->GetDataType()).GetString());
    return false;
}

bool SameView(const aclTensor* lhs, const aclTensor* rhs)
{
    return lhs && rhs && lhs->GetStorageAddr() && rhs->GetStorageAddr() &&
           (lhs == rhs ||
            (lhs->GetStorageAddr() == rhs->GetStorageAddr() && lhs->GetViewOffset() == rhs->GetViewOffset() &&
             lhs->GetViewStrides() == rhs->GetViewStrides() && lhs->GetViewShape() == rhs->GetViewShape()));
}

using ByteSpan = std::pair<__int128, __int128>;

bool FitsStorage(const aclTensor* tensor, __int128 last)
{
    const auto& storage = tensor->GetStorageShape();
    if (storage.GetDimNum() == 0) {
        return true;
    }
    __int128 capacity = 1;
    for (size_t axis = 0; axis < storage.GetDimNum(); ++axis) {
        const auto dim = storage.GetDim(axis);
        if (dim <= 0) {
            return false;
        }
        capacity *= dim;
        if (capacity > std::numeric_limits<int64_t>::max()) {
            return false;
        }
    }
    return last < capacity;
}

bool GetLinearViewSpan(const aclTensor* tensor, const char* name, ByteSpan& span)
{
    span = {};
    if (!tensor) {
        return true;
    }
    const auto& shape = tensor->GetViewShape();
    const auto& strides = tensor->GetViewStrides();
    const size_t rank = shape.GetDimNum();
    const __int128 first = tensor->GetViewOffset();
    if (first < 0 || (strides.size() != 0 && strides.size() != rank)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "PanguGemmSyrk expected %s offset >= 0 and stride rank 0 or %zu, actual offset=%ld stride rank=%zu.",
                name, rank, tensor->GetViewOffset(), static_cast<size_t>(strides.size()));
        return false;
    }
    bool empty = false;
    __int128 last = first;
    __int128 denseStride = 1;
    for (size_t axis = rank; axis > 0; --axis) {
        const auto dim = shape.GetDim(axis - 1);
        const __int128 stride = strides.size() == 0 ? denseStride : strides[axis - 1];
        if (stride < 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected %s stride >= 0 on axis %zu, actual stride=%ld.",
                    name, axis - 1, static_cast<int64_t>(stride));
            return false;
        }
        if (dim == 0) {
            empty = true;
            continue;
        }
        last += (dim - 1) * stride;
        denseStride *= dim;
    }
    if (empty) {
        return true;
    }
    if (last > std::numeric_limits<int64_t>::max() || !FitsStorage(tensor, last)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "PanguGemmSyrk expected %s view to fit storage and int64 indexing, actual shape=%s offset=%ld storage=%s.",
            name, op::ToString(shape).GetString(), tensor->GetViewOffset(),
            op::ToString(tensor->GetStorageShape()).GetString());
        return false;
    }
    if (tensor->GetStorageAddr()) {
        const auto address = reinterpret_cast<uintptr_t>(tensor->GetStorageAddr());
        const int64_t elementBytes = tensor->GetDataType() == op::DataType::DT_FLOAT ? 4 : 2;
        span = {address + first * elementBytes, address + (last + 1) * elementBytes};
    }
    return true;
}

bool StorageOverlaps(const ByteSpan& lhs, const ByteSpan& rhs)
{
    return lhs.first < rhs.second && rhs.first < lhs.second;
}

bool ValidateShape(const aclTensor* inputMatrix, const aclTensor* residualMatrix, const aclTensor* outputMatrix,
                   bool transposeA, bool assumeSymmetricA, bool& emptyReduction)
{
    const auto& shape = inputMatrix->GetViewShape();
    const size_t rank = shape.GetDimNum();
    if (rank != MATRIX_RANK && rank != BATCHED_MATRIX_RANK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected a rank of 2 or 3, actual rank=%zu.", rank);
        return false;
    }
    const int64_t rows = shape.GetDim(rank - (transposeA ? 1 : MATRIX_RANK));
    const int64_t reductionLength = shape.GetDim(rank - (transposeA ? MATRIX_RANK : 1));
    const auto& outShape = outputMatrix->GetViewShape();
    if (rows < 0 || rows > std::numeric_limits<int32_t>::max() || reductionLength < 0 ||
        reductionLength > std::numeric_limits<int32_t>::max()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "PanguGemmSyrk expected nonnegative int32 rows/reduce, actual rows=%ld reduce=%ld.", rows,
                reductionLength);
        return false;
    }
    if (assumeSymmetricA && rows != reductionLength) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "PanguGemmSyrk expected square a when assumeSymmetricA=true, actual rows=%ld reduce=%ld.", rows,
                reductionLength);
        return false;
    }
    if (outShape.GetDimNum() != rank || outShape.GetDim(rank - MATRIX_RANK) != rows ||
        outShape.GetDim(rank - 1) != rows) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "PanguGemmSyrk expected out rank=%zu with trailing dimensions [%ld,%ld], actual shape=%s.", rank, rows,
                rows, op::ToString(outShape).GetString());
        return false;
    }
    if (rank == BATCHED_MATRIX_RANK && (shape.GetDim(0) < 0 || shape.GetDim(0) > std::numeric_limits<int32_t>::max() ||
                      shape.GetDim(0) != outShape.GetDim(0))) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "PanguGemmSyrk expected matching int32 batch, actual a batch=%ld out batch=%ld.", shape.GetDim(0),
                outShape.GetDim(0));
        return false;
    }
    if (residualMatrix && residualMatrix->GetViewShape() != outShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected c shape=%s to match out, actual c shape=%s.",
                op::ToString(outShape).GetString(), op::ToString(residualMatrix->GetViewShape()).GetString());
        return false;
    }
    emptyReduction = reductionLength == 0;
    return true;
}

aclnnStatus EnqueueSyrk(const aclTensor* inputMatrix, const aclTensor* residualMatrix, aclTensor* outputMatrix,
                        bool transposeA, bool assumeSymmetricA, float alpha, float beta, bool sameView, bool inplace,
                        aclOpExecutor* executor)
{
    return l0op::PanguGemmSyrk(inputMatrix, residualMatrix, outputMatrix, transposeA, assumeSymmetricA, alpha, beta,
                               sameView, inplace, executor) ?
               ACLNN_SUCCESS :
               ACLNN_ERR_INNER_NULLPTR;
}
} // namespace

extern "C" aclnnStatus aclnnPanguGemmSyrkGetWorkspaceSize(const aclTensor* inputMatrix, const aclTensor* residualMatrix,
                                                          const aclScalar* alphaOptional, const aclScalar* betaOptional,
                                                          bool transposeA, const char* fillMode, bool assumeSymmetricA,
                                                          aclTensor* outputMatrix, uint64_t* workspaceSize,
                                                          aclOpExecutor** executor)
{
    if (!inputMatrix || !outputMatrix || !workspaceSize || !executor) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR,
                "PanguGemmSyrk expected non-null a/out/workspaceSize/executor, actual a=%s out=%s "
                "workspaceSize=%s executor=%s.",
                inputMatrix ? "set" : "null", outputMatrix ? "set" : "null", workspaceSize ? "set" : "null",
                executor ? "set" : "null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto socVersion = op::GetCurrentPlatformInfo().GetSocVersion();
    if (socVersion != op::SocVersion::ASCEND910_95) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk requires Ascend 950, actual soc=%d.",
                static_cast<int32_t>(socVersion));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (fillMode == nullptr) {
        fillMode = "full";
    }
    if (std::strcmp(fillMode, "full") != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected fillMode=full, actual fillMode=%s.", fillMode);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!IsSupportedScalar(alphaOptional, "alphaOptional") || !IsSupportedScalar(betaOptional, "betaOptional")) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto dtype = inputMatrix->GetDataType();
    const float alpha = alphaOptional ? alphaOptional->ToFloat() : 1.0f;
    const float beta = betaOptional ? betaOptional->ToFloat() : 0.0f;
    const auto validDtype = dtype == op::DataType::DT_BF16 || dtype == op::DataType::DT_FLOAT16 ||
                            dtype == op::DataType::DT_FLOAT;
    if (!validDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected a dtype BF16, FLOAT16 or FLOAT, actual dtype=%s.",
                op::ToString(dtype).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (outputMatrix->GetDataType() != dtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected out dtype=%s, actual dtype=%s.",
                op::ToString(dtype).GetString(), op::ToString(outputMatrix->GetDataType()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (residualMatrix && residualMatrix->GetDataType() != dtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected c dtype=%s, actual dtype=%s.",
                op::ToString(dtype).GetString(), op::ToString(residualMatrix->GetDataType()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool needsResidual = beta != 0.0f;
    if (needsResidual && !residualMatrix) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected c when beta is nonzero, actual c=null.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    bool emptyReduction = false;
    if (!ValidateShape(inputMatrix, residualMatrix, outputMatrix, transposeA, assumeSymmetricA, emptyReduction)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!IsDenseFormat(inputMatrix)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected a format ND or rank-3 NCL, actual format=%d.",
                static_cast<int32_t>(inputMatrix->GetStorageFormat()));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!IsDenseFormat(outputMatrix)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected out format ND or rank-3 NCL, actual format=%d.",
                static_cast<int32_t>(outputMatrix->GetStorageFormat()));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (residualMatrix && !IsDenseFormat(residualMatrix)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected c format ND or rank-3 NCL, actual format=%d.",
                static_cast<int32_t>(residualMatrix->GetStorageFormat()));
        return ACLNN_ERR_PARAM_INVALID;
    }
    ByteSpan inputSpan;
    ByteSpan residualSpan;
    ByteSpan outputSpan;
    if (!GetLinearViewSpan(inputMatrix, "a", inputSpan) || !GetLinearViewSpan(residualMatrix, "c", residualSpan) ||
        !GetLinearViewSpan(outputMatrix, "out", outputSpan)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!op::IsContiguous(outputMatrix)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected contiguous out, actual out is noncontiguous.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (StorageOverlaps(inputSpan, outputSpan)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguGemmSyrk expected a and out not to overlap, actual they overlap.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool inplace = SameView(residualMatrix, outputMatrix);
    if (!inplace && StorageOverlaps(residualSpan, outputSpan)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "PanguGemmSyrk expected c/out to be disjoint or the same view, actual partial overlap.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // A cache hit returns immediately. Validate storage first and key the plan by both view relationships.
    const bool sameView = SameView(inputMatrix, residualMatrix);
    L2_DFX_PHASE_1(aclnnPanguGemmSyrk,
                   DFX_IN(inputMatrix, residualMatrix, alphaOptional, betaOptional, transposeA, fillMode,
                          assumeSymmetricA, sameView, inplace),
                   DFX_OUT(outputMatrix));

    auto plan = CREATE_EXECUTOR();
    if (!plan.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    if (!outputMatrix->IsEmpty()) {
        auto* logicalOutput = plan->CreateView(outputMatrix, outputMatrix->GetViewShape(),
                                               outputMatrix->GetStorageShape(), outputMatrix->GetViewStrides(),
                                               outputMatrix->GetViewOffset());
        if (!logicalOutput) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
        logicalOutput->SetStorageShape(outputMatrix->GetViewShape());
        logicalOutput->SetOriginalShape(outputMatrix->GetViewShape());
        const auto* source = emptyReduction ? residualMatrix : inputMatrix;
        const auto* input = emptyReduction && !needsResidual ? logicalOutput : l0op::Contiguous(source, plan.get());
        const aclTensor* residual = nullptr;
        if (needsResidual) {
            const bool reuseInput = emptyReduction || (assumeSymmetricA && sameView);
            residual = reuseInput ? input : l0op::Contiguous(residualMatrix, plan.get());
        }
        if (!input || (needsResidual && !residual)) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
        const float effectiveAlpha = emptyReduction ? 0.0f : alpha;
        const auto status = EnqueueSyrk(input, residual, logicalOutput, transposeA, assumeSymmetricA, effectiveAlpha,
                                        beta, sameView, inplace, plan.get());
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }
    *workspaceSize = plan->GetWorkspaceSize();
    plan.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnPanguGemmSyrk(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnPanguGemmSyrk);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
