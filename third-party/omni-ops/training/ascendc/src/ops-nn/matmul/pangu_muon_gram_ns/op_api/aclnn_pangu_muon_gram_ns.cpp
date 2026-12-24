/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_pangu_muon_gram_ns.h"
#include "pangu_muon_gram_ns.h"

#include <cstdint>
#include <limits>

#include "aclnn/acl_meta.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_errno.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

namespace {

constexpr size_t PHYSICAL_RANK = 3;
constexpr int64_t MIN_BATCH = 1;
constexpr int64_t MAX_BATCH = 65535;
constexpr int64_t DIM_ALIGN = 64;
constexpr int64_t MAX_MATRIX_DIM = 65408;
constexpr uint64_t ADDRESS_ALIGN_BYTES = 32;
constexpr uint64_t BF16_BYTES = sizeof(uint16_t);

struct TensorByteRange {
    uintptr_t begin = 0;
    uintptr_t end = 0;
};

bool IsDense3dFormat(op::Format format)
{
    // torch_ops_extension ConvertType tags 3D base-format tensors as FORMAT_NCL.
    return format == op::Format::FORMAT_ND || format == op::Format::FORMAT_NCL;
}

bool ValidatePhysicalTensor(const aclTensor* tensor, const char* name, int64_t batch, int64_t reduction, int64_t rows,
                            TensorByteRange& range)
{
    if (tensor->GetDataType() != op::DataType::DT_BF16) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s must be BF16, got dtype %d.", name,
                static_cast<int>(tensor->GetDataType()));
        return false;
    }
    if (!IsDense3dFormat(tensor->GetStorageFormat()) || !IsDense3dFormat(tensor->GetViewFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s requires ND/NCL dense format, got %d and %d.", name,
                static_cast<int>(tensor->GetStorageFormat()), static_cast<int>(tensor->GetViewFormat()));
        return false;
    }

    const auto& shape = tensor->GetViewShape();
    const auto& strides = tensor->GetViewStrides();
    if (strides.size() != PHYSICAL_RANK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s requires three strides.", name);
        return false;
    }
    if (shape[0] != batch || shape[1] != reduction || shape[2] != rows) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s shape mismatch.", name);
        return false;
    }
    const int64_t expectedBatchStride = reduction * rows;
    if (strides[2] != 1 || strides[1] != rows || strides[0] < 0 || (batch > 1 && strides[0] != expectedBatchStride)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "PanguMuonGramNs %s must be physically contiguous [B, K, M], got strides [%lld, %lld, %lld].", name,
                static_cast<long long>(strides[0]), static_cast<long long>(strides[1]),
                static_cast<long long>(strides[2]));
        return false;
    }

    const int64_t offset = tensor->GetViewOffset();
    if (offset < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s view offset must be non-negative, got %lld.", name,
                static_cast<long long>(offset));
        return false;
    }

    const auto& storage = tensor->GetStorageShape();
    const uint64_t maxElems = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / BF16_BYTES;
    uint64_t storageElems = 1;
    for (size_t i = 0; i < storage.GetDimNum(); ++i) {
        const int64_t dim = storage.GetDim(i);
        if (dim <= 0 || static_cast<uint64_t>(dim) > maxElems / storageElems) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s has invalid storage dimension %zu.", name, i);
            return false;
        }
        storageElems *= static_cast<uint64_t>(dim);
    }
    const uint64_t numel = static_cast<uint64_t>(batch) * reduction * rows;
    const uint64_t uOffset = static_cast<uint64_t>(offset);
    if (uOffset > storageElems || numel > storageElems - uOffset) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s view exceeds storage capacity.", name);
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(tensor->GetStorageAddr());
    if (base == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s storage address is nullptr.", name);
        return false;
    }
    const uint64_t byteOffset = uOffset * BF16_BYTES;
    const uint64_t byteSize = numel * BF16_BYTES;
    if (byteOffset > std::numeric_limits<uintptr_t>::max() - base ||
        byteSize > std::numeric_limits<uintptr_t>::max() - (base + static_cast<uintptr_t>(byteOffset))) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s address range overflows.", name);
        return false;
    }

    const uintptr_t begin = base + static_cast<uintptr_t>(byteOffset);
    if (begin % ADDRESS_ALIGN_BYTES != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs %s address must be 32-byte aligned.", name);
        return false;
    }

    range.begin = begin;
    range.end = begin + static_cast<uintptr_t>(byteSize);
    return true;
}

template <typename TensorType>
TensorType* PrepareKernelTensor(TensorType* tensor, aclOpExecutor* executor)
{
    const auto& shape = tensor->GetViewShape();
    if (tensor->GetViewOffset() == 0 && tensor->GetStorageShape() == shape && tensor->GetOriginalShape() == shape &&
        tensor->GetStorageFormat() == op::Format::FORMAT_ND && tensor->GetViewFormat() == op::Format::FORMAT_ND &&
        tensor->GetOriginalFormat() == op::Format::FORMAT_ND) {
        return tensor;
    }
    // Preserve storage identity and offset when the executor updates cached addresses.
    auto* view = executor->CreateView(tensor, shape, tensor->GetViewOffset());
    if (view == nullptr) {
        return nullptr;
    }
    view->SetViewShape(shape);
    view->SetOriginalShape(shape);
    view->SetStorageShape(shape);
    view->SetViewFormat(op::Format::FORMAT_ND);
    view->SetOriginalFormat(op::Format::FORMAT_ND);
    view->SetStorageFormat(op::Format::FORMAT_ND);
    return view;
}

} // namespace

extern "C" aclnnStatus aclnnPanguMuonGramNsGetWorkspaceSize(const aclTensor* g, aclTensor* y, uint64_t* workspaceSize,
                                                            aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnPanguMuonGramNs, DFX_IN(g), DFX_OUT(y));
    if (g == nullptr || y == nullptr || workspaceSize == nullptr || executor == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto& gShape = g->GetViewShape();
    if (gShape.GetDimNum() != PHYSICAL_RANK || y->GetViewShape().GetDimNum() != PHYSICAL_RANK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs expects rank 3 tensors [B, K, M].");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t batch = gShape[0];
    const int64_t reduction = gShape[1];
    const int64_t rows = gShape[2];
    if (batch < MIN_BATCH || batch > MAX_BATCH || rows <= 0 || reduction <= 0 || rows > MAX_MATRIX_DIM ||
        reduction > MAX_MATRIX_DIM || (rows % DIM_ALIGN) != 0 || (reduction % DIM_ALIGN) != 0 || reduction < rows) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "PanguMuonGramNs invalid physical shape [%lld, %lld, %lld]; expected B in [1, %lld], "
                "K and M multiples of 64 in [64, %lld] with K >= M.",
                static_cast<long long>(batch), static_cast<long long>(reduction), static_cast<long long>(rows),
                static_cast<long long>(MAX_BATCH), static_cast<long long>(MAX_MATRIX_DIM));
        return ACLNN_ERR_PARAM_INVALID;
    }

    TensorByteRange gRange{};
    TensorByteRange yRange{};
    if (!ValidatePhysicalTensor(g, "g", batch, reduction, rows, gRange) ||
        !ValidatePhysicalTensor(y, "y", batch, reduction, rows, yRange)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (gRange.begin < yRange.end && yRange.begin < gRange.end) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "PanguMuonGramNs g and y must not alias or overlap.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto holder = CREATE_EXECUTOR();
    if (holder.get() == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }

    const auto* kernelG = PrepareKernelTensor(g, holder.get());
    auto* kernelY = PrepareKernelTensor(y, holder.get());
    if (kernelG == nullptr || kernelY == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const aclnnStatus status = l0op::PanguMuonGramNs(kernelG, kernelY, holder.get());
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    *workspaceSize = holder->GetWorkspaceSize();
    holder.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnPanguMuonGramNs(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnPanguMuonGramNs);
    if (executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "PanguMuonGramNs executor is nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (workspaceSize != 0 && workspace == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "PanguMuonGramNs workspace is nullptr with nonzero workspaceSize.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
