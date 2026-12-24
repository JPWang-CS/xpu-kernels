/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../op_kernel/common/projection_geometry.h"
#include "aclnn_pangu_engram_mhc.h"

#include <cmath>
#include <initializer_list>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "pangu_engram_mhc.h"

using namespace op;

namespace {

bool IsFixedEpsilon(double epsilon)
{
    return std::isfinite(epsilon) && static_cast<float>(epsilon) == 1e-6F;
}

bool IsPlain(const aclTensor* tensor)
{
    return tensor != nullptr && !op::IsPrivateFormat(tensor->GetViewFormat());
}

bool SameShape(const aclTensor* lhs, const aclTensor* rhs)
{
    const auto left = lhs->GetViewShape();
    const auto right = rhs->GetViewShape();
    if (left.GetDimNum() != right.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < left.GetDimNum(); ++i) {
        if (left.GetDim(i) != right.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool CheckPrefixTail(
    const aclTensor* residual, const aclTensor* tensor, size_t tail, std::initializer_list<int64_t> tailValues
)
{
    const auto base = residual->GetViewShape();
    const auto actual = tensor->GetViewShape();
    if (actual.GetDimNum() != base.GetDimNum() - 2U + tail || tailValues.size() != tail) {
        return false;
    }
    for (size_t i = 0; i < base.GetDimNum() - 2U; ++i) {
        if (actual.GetDim(i) != base.GetDim(i)) {
            return false;
        }
    }
    size_t offset = actual.GetDimNum() - tail;
    size_t index = 0;
    for (const int64_t value : tailValues) {
        if (actual.GetDim(offset + index++) != value) {
            return false;
        }
    }
    return true;
}

bool ValidateTensorContract(
    const aclTensor* residualIn, const aclTensor* hOut, const aclTensor* hPost, const aclTensor* hRes,
    const aclTensor* memory, const aclTensor* keyWeights, const aclTensor* valueWeights, const aclTensor* keyGamma,
    const aclTensor* queryGamma, const aclTensor* postGamma, const aclTensor* blockPostGamma,
    const aclTensor* residualOut, double epsilon
)
{
    if (!IsFixedEpsilon(epsilon) || !IsPlain(residualIn) || !IsPlain(hOut) || !IsPlain(hPost) || !IsPlain(hRes) ||
        !IsPlain(memory) || !IsPlain(keyWeights) || !IsPlain(valueWeights) || !IsPlain(keyGamma) ||
        !IsPlain(queryGamma) || !IsPlain(postGamma) || (blockPostGamma != nullptr && !IsPlain(blockPostGamma)) ||
        !IsPlain(residualOut)) {
        return false;
    }
    if (residualIn->GetDataType() != DataType::DT_BF16 || hOut->GetDataType() != DataType::DT_BF16 ||
        hPost->GetDataType() != DataType::DT_FLOAT || hRes->GetDataType() != DataType::DT_FLOAT ||
        keyGamma->GetDataType() != DataType::DT_BF16 || queryGamma->GetDataType() != DataType::DT_BF16 ||
        (blockPostGamma != nullptr && blockPostGamma->GetDataType() != DataType::DT_FLOAT) ||
        residualOut->GetDataType() != DataType::DT_BF16 || !SameShape(residualIn, residualOut)) {
        return false;
    }
    const auto residualShape = residualIn->GetViewShape();
    if ((residualShape.GetDimNum() != 3U && residualShape.GetDimNum() != 4U) ||
        residualShape.GetDim(residualShape.GetDimNum() - 2U) != 4) {
        return false;
    }
    const int64_t hidden = residualShape.GetDim(residualShape.GetDimNum() - 1U);
    const bool panelGeometry = hidden == EngramGeometry::Panel::hidden;
    const bool waveGeometry = hidden == EngramGeometry::Wave::hidden;
    if (!panelGeometry && !waveGeometry) {
        return false;
    }
    uint64_t rows = 1;
    for (size_t i = 0; i < residualShape.GetDimNum() - 2U; ++i) {
        if (residualShape.GetDim(i) <= 0 || residualShape.GetDim(i) > EngramGeometry::kMaxRows) {
            return false;
        }
        rows *= static_cast<uint64_t>(residualShape.GetDim(i));
    }
    if (rows < EngramGeometry::kMinRows || rows > EngramGeometry::kMaxRows ||
        rows % EngramGeometry::kRowAlignment != 0U) {
        return false;
    }
    const int64_t memoryWidth = panelGeometry ? EngramGeometry::Panel::memoryWidth : EngramGeometry::Wave::memoryWidth;
    if (!CheckPrefixTail(residualIn, hOut, 1, {hidden}) || !CheckPrefixTail(residualIn, hPost, 1, {4}) ||
        !CheckPrefixTail(residualIn, hRes, 2, {4, 4}) || !CheckPrefixTail(residualIn, memory, 1, {memoryWidth}) ||
        keyWeights->GetViewShape().GetDimNum() != 3U || keyWeights->GetViewShape().GetDim(0) != 4 ||
        keyWeights->GetViewShape().GetDim(1) != memoryWidth || keyWeights->GetViewShape().GetDim(2) != hidden ||
        valueWeights->GetViewShape().GetDimNum() != 2U || valueWeights->GetViewShape().GetDim(0) != memoryWidth ||
        valueWeights->GetViewShape().GetDim(1) != hidden || keyGamma->GetViewShape().GetDimNum() != 2U ||
        keyGamma->GetViewShape().GetDim(0) != 4 || keyGamma->GetViewShape().GetDim(1) != hidden ||
        queryGamma->GetViewShape().GetDimNum() != 2U || queryGamma->GetViewShape().GetDim(0) != 4 ||
        queryGamma->GetViewShape().GetDim(1) != hidden) {
        return false;
    }
    const auto projectionType = memory->GetDataType();
    if ((projectionType != DataType::DT_BF16 && projectionType != DataType::DT_FLOAT8_E4M3FN) ||
        keyWeights->GetDataType() != projectionType || valueWeights->GetDataType() != projectionType ||
        (projectionType == DataType::DT_FLOAT8_E4M3FN && waveGeometry &&
         rows % EngramGeometry::kWaveRowAlignment != 0U)) {
        return false;
    }
    const auto postShape = postGamma->GetViewShape();
    if (postShape.GetDimNum() != 1U || postShape.GetDim(0) != hidden ||
        postGamma->GetDataType() != (panelGeometry ? DataType::DT_FLOAT : DataType::DT_BF16)) {
        return false;
    }
    if (blockPostGamma != nullptr) {
        const auto blockShape = blockPostGamma->GetViewShape();
        if (blockShape.GetDimNum() != 1U || blockShape.GetDim(0) != 4 * hidden) {
            return false;
        }
    }
    return true;
}

} // namespace

extern "C" {

aclnnStatus aclnnPanguEngramMhcGetWorkspaceSize(
    const aclTensor* residualIn, const aclTensor* hOut, const aclTensor* hPost, const aclTensor* hRes,
    const aclTensor* memory, const aclTensor* keyWeights, const aclTensor* valueWeights, const aclTensor* keyGamma,
    const aclTensor* queryGamma, const aclTensor* postGamma, const aclTensor* blockPostGamma, const double epsilon,
    aclTensor* residualOut,
    uint64_t* workspaceSize, aclOpExecutor** executor
)
{
    L2_DFX_PHASE_1(
        aclnnPanguEngramMhc,
        DFX_IN(
            residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma,
            blockPostGamma, epsilon
        ),
        DFX_OUT(residualOut)
    );
    CHECK_RET(workspaceSize != nullptr && executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(
        residualIn != nullptr && hOut != nullptr && hPost != nullptr && hRes != nullptr && memory != nullptr &&
            keyWeights != nullptr && valueWeights != nullptr && keyGamma != nullptr && queryGamma != nullptr &&
            postGamma != nullptr && residualOut != nullptr,
        ACLNN_ERR_PARAM_NULLPTR
    );
    CHECK_RET(
        ValidateTensorContract(
            residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma,
            blockPostGamma, residualOut, epsilon
        ),
        ACLNN_ERR_PARAM_INVALID
    );

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    if (residualIn->IsEmpty()) {
        *workspaceSize = 0U;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const aclTensor* contiguousResidualIn = l0op::Contiguous(residualIn, uniqueExecutor.get());
    const aclTensor* contiguousHOut = l0op::Contiguous(hOut, uniqueExecutor.get());
    const aclTensor* contiguousHPost = l0op::Contiguous(hPost, uniqueExecutor.get());
    const aclTensor* contiguousHRes = l0op::Contiguous(hRes, uniqueExecutor.get());
    const aclTensor* contiguousMemory = l0op::Contiguous(memory, uniqueExecutor.get());
    const aclTensor* contiguousKeyWeights = l0op::Contiguous(keyWeights, uniqueExecutor.get());
    const aclTensor* contiguousValueWeights = l0op::Contiguous(valueWeights, uniqueExecutor.get());
    const aclTensor* contiguousKeyGamma = l0op::Contiguous(keyGamma, uniqueExecutor.get());
    const aclTensor* contiguousQueryGamma = l0op::Contiguous(queryGamma, uniqueExecutor.get());
    const aclTensor* contiguousPostGamma = l0op::Contiguous(postGamma, uniqueExecutor.get());
    const aclTensor* contiguousBlockPostGamma = blockPostGamma == nullptr
                                                    ? nullptr
                                                    : l0op::Contiguous(blockPostGamma, uniqueExecutor.get());
    CHECK_RET(
        contiguousResidualIn != nullptr && contiguousHOut != nullptr && contiguousHPost != nullptr &&
            contiguousHRes != nullptr && contiguousMemory != nullptr && contiguousKeyWeights != nullptr &&
            contiguousValueWeights != nullptr && contiguousKeyGamma != nullptr && contiguousQueryGamma != nullptr &&
            contiguousPostGamma != nullptr && (blockPostGamma == nullptr || contiguousBlockPostGamma != nullptr),
        ACLNN_ERR_INNER_NULLPTR
    );

    CHECK_RET(
        PanguEngramMhcl0op::PanguEngramMhc(
            contiguousResidualIn, contiguousHOut, contiguousHPost, contiguousHRes, contiguousMemory,
            contiguousKeyWeights, contiguousValueWeights, contiguousKeyGamma, contiguousQueryGamma, contiguousPostGamma,
            contiguousBlockPostGamma, epsilon, residualOut, uniqueExecutor.get()
        ),
        ACLNN_ERR_INNER_NULLPTR
    );
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnPanguEngramMhc(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnPanguEngramMhc);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

} // extern "C"
