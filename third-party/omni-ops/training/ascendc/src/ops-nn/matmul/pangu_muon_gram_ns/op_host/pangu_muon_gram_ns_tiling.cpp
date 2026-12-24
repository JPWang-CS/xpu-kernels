/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pangu_muon_gram_ns_tiling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr size_t PHYSICAL_RANK = 3;
constexpr int64_t MIN_BATCH = 1;
constexpr int64_t MAX_BATCH = 65535;
constexpr int64_t DIM_ALIGN = 64;
constexpr int64_t MAX_MATRIX_DIM = 65408;
constexpr uint64_t TILE_ALIGN = 128;
constexpr uint64_t WORKSPACE_MM_COEFF = 16;
constexpr uint64_t WORKSPACE_MK_NO_TAIL_COEFF = 6;
constexpr uint64_t WORKSPACE_MK_TAIL_COEFF = 10;
constexpr uint64_t WORKSPACE_FIXED_BYTES = 131072;
constexpr uint32_t MAX_CORES = 32;
constexpr uint32_t VECTORS_PER_CUBE = 2;
constexpr uint64_t TILING_KEY_DEFAULT = 0;

uint64_t AlignUp128(int64_t dim)
{
    return ((static_cast<uint64_t>(dim) + TILE_ALIGN - 1ULL) / TILE_ALIGN) * TILE_ALIGN;
}

uint64_t ComputeUserWorkspaceBytes(int64_t reduction, int64_t rows)
{
    const uint64_t m = AlignUp128(rows);
    const uint64_t k = AlignUp128(reduction);
    const bool noTail = (m == static_cast<uint64_t>(rows)) && (k == static_cast<uint64_t>(reduction));
    const uint64_t mkCoeff = noTail ? WORKSPACE_MK_NO_TAIL_COEFF : WORKSPACE_MK_TAIL_COEFF;
    return WORKSPACE_MM_COEFF * m * m + mkCoeff * m * k + WORKSPACE_FIXED_BYTES;
}

ge::graphStatus TilingParsePanguMuonGramNs(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PanguMuonGramNs", "TilingParse context is nullptr.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPanguMuonGramNs(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PanguMuonGramNs", "Tiling context is nullptr.");
        return ge::GRAPH_FAILED;
    }

    const auto* gShape = context->GetInputShape(0);
    const auto* yShape = context->GetOutputShape(0);
    const auto* gDesc = context->GetInputDesc(0);
    const auto* yDesc = context->GetOutputDesc(0);
    if (gShape == nullptr || yShape == nullptr || gDesc == nullptr || yDesc == nullptr) {
        OP_LOGE(context->GetNodeName(), "Input or output tensor descriptor is nullptr.");
        return ge::GRAPH_FAILED;
    }
    if (gDesc->GetDataType() != ge::DT_BF16 || yDesc->GetDataType() != ge::DT_BF16) {
        OP_LOGE(context->GetNodeName(), "PanguMuonGramNs requires BF16 input and output, got %d and %d.",
                static_cast<int>(gDesc->GetDataType()), static_cast<int>(yDesc->GetDataType()));
        return ge::GRAPH_FAILED;
    }

    const auto& gOrigin = gShape->GetOriginShape();
    const auto& yOrigin = yShape->GetOriginShape();
    if (gOrigin.GetDimNum() != PHYSICAL_RANK || yOrigin.GetDimNum() != PHYSICAL_RANK) {
        OP_LOGE(context->GetNodeName(), "PanguMuonGramNs requires rank 3 [B, K, M], got %zu and %zu.",
                gOrigin.GetDimNum(), yOrigin.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    const int64_t batch = gOrigin.GetDim(0);
    const int64_t reduction = gOrigin.GetDim(1);
    const int64_t rows = gOrigin.GetDim(2);
    if (yOrigin.GetDim(0) != batch || yOrigin.GetDim(1) != reduction || yOrigin.GetDim(2) != rows) {
        OP_LOGE(context->GetNodeName(), "Output shape must match input shape [%lld, %lld, %lld].",
                static_cast<long long>(batch), static_cast<long long>(reduction), static_cast<long long>(rows));
        return ge::GRAPH_FAILED;
    }
    if (batch < MIN_BATCH || batch > MAX_BATCH) {
        OP_LOGE(context->GetNodeName(), "Batch dimension must be in [1, %lld], got %lld.",
                static_cast<long long>(MAX_BATCH), static_cast<long long>(batch));
        return ge::GRAPH_FAILED;
    }
    if (rows <= 0 || reduction <= 0 || rows > MAX_MATRIX_DIM || reduction > MAX_MATRIX_DIM || (rows % DIM_ALIGN) != 0 ||
        (reduction % DIM_ALIGN) != 0 || reduction < rows) {
        OP_LOGE(
            context->GetNodeName(), "Matrix dims [K=%lld, M=%lld] must be multiples of 64 in [64, %lld] with K >= M.",
            static_cast<long long>(reduction), static_cast<long long>(rows), static_cast<long long>(MAX_MATRIX_DIM));
        return ge::GRAPH_FAILED;
    }

    // The kernel uses dense ND addressing. A format with physical padding needs different row strides.
    if (gShape->GetStorageShape() != gOrigin || yShape->GetStorageShape() != yOrigin) {
        OP_LOGE(context->GetNodeName(), "Expected dense ND storage for both tensors.");
        return ge::GRAPH_FAILED;
    }

    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "Platform info is nullptr.");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    if (platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND950) {
        OP_LOGE(context->GetNodeName(), "PanguMuonGramNs requires Ascend 950.");
        return ge::GRAPH_FAILED;
    }
    const uint32_t aicCores = platform.GetCoreNumAic();
    const uint32_t aivCores = platform.GetCoreNumAiv();
    const uint32_t cores = std::min(std::min(aicCores, aivCores / VECTORS_PER_CUBE), MAX_CORES);
    if (cores == 0U) {
        OP_LOGE(context->GetNodeName(), "Available MIX 1:2 cores must be >= 1, got AIC=%u and AIV=%u.", aicCores,
                aivCores);
        return ge::GRAPH_FAILED;
    }

    const uint64_t userWorkspace = ComputeUserWorkspaceBytes(reduction, rows);
    const uint64_t sysWorkspace = static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize());
    if (userWorkspace > std::numeric_limits<size_t>::max() ||
        sysWorkspace > std::numeric_limits<size_t>::max() - userWorkspace) {
        OP_LOGE(context->GetNodeName(), "Workspace size exceeds the addressable range.");
        return ge::GRAPH_FAILED;
    }
    PanguMuonGramNsTilingData tilingData;
    tilingData.set_batch(static_cast<int32_t>(batch));
    tilingData.set_rows(static_cast<int32_t>(rows));
    tilingData.set_reduction(static_cast<int32_t>(reduction));
    tilingData.set_cores(static_cast<int32_t>(cores));

    auto* rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetData() == nullptr) {
        OP_LOGE(context->GetNodeName(), "Raw tiling data buffer is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const size_t tilingSize = tilingData.GetDataSize();
    const size_t tilingCapacity = rawTilingData->GetCapacity();
    if (tilingSize > tilingCapacity) {
        OP_LOGE(context->GetNodeName(), "Tiling buffer requires %zu bytes, capacity is %zu bytes.", tilingSize,
                tilingCapacity);
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(rawTilingData->GetData(), tilingCapacity);
    rawTilingData->SetDataSize(tilingSize);

    auto* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        OP_LOGE(context->GetNodeName(), "Workspace size output pointer is nullptr.");
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(sysWorkspace + userWorkspace);

    // Cross-core barriers require every MIX group to be resident.
    constexpr uint32_t synchronizeAllCores = 1;
    if (context->SetTilingKey(TILING_KEY_DEFAULT) != ge::GRAPH_SUCCESS ||
        context->SetBlockDim(cores) != ge::GRAPH_SUCCESS ||
        context->SetScheduleMode(synchronizeAllCores) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to configure the MIX launch with %u blocks.", cores);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_OPTILING(PanguMuonGramNs)
    .Tiling(TilingPanguMuonGramNs)
    .TilingParse<PanguMuonGramNsCompileInfo>(TilingParsePanguMuonGramNs);

} // namespace optiling
