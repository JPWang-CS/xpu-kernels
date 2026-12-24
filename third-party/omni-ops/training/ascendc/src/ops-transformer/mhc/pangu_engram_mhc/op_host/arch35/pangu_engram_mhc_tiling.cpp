/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../pangu_engram_mhc_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "tiling_base.h"
#include "tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr int64_t kResidualInput = 0;
constexpr int64_t kHOutInput = 1;
constexpr int64_t kHPostInput = 2;
constexpr int64_t kHResInput = 3;
constexpr int64_t kMemoryInput = 4;
constexpr int64_t kKeyWeightsInput = 5;
constexpr int64_t kValueWeightsInput = 6;
constexpr int64_t kKeyGammaInput = 7;
constexpr int64_t kQueryGammaInput = 8;
constexpr int64_t kPostGammaInput = 9;
constexpr int64_t kBlockPostGammaInput = 10;

constexpr int64_t kOutput = 0;
constexpr int64_t kEpsilonAttrIndex = 0;

bool SameShape(const gert::Shape& actual, std::initializer_list<int64_t> expected)
{
    if (actual.GetDimNum() != expected.size()) {
        return false;
    }
    size_t index = 0;
    for (const int64_t value : expected) {
        if (actual.GetDim(index++) != value) {
            return false;
        }
    }
    return true;
}

uint64_t Product(const gert::Shape& shape, size_t count)
{
    uint64_t value = 1U;
    for (size_t i = 0; i < count; ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim <= 0 || value > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dim)) {
            return 0U;
        }
        value *= static_cast<uint64_t>(dim);
    }
    return value;
}

class PanguEngramMhcTilingBaseArch35 : public AiInfraOps::Transformer::OpTiling::TilingBase {
  public:
    explicit PanguEngramMhcTilingBaseArch35(gert::TilingContext* context)
        : AiInfraOps::Transformer::OpTiling::TilingBase(context)
    {
    }

  protected:
    bool IsCapable() override
    {
        return true;
    }

    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

  private:
    ge::graphStatus ParseInputs();
    ge::graphStatus CheckShapeAndDtype();
    bool CheckDescriptor(int64_t index) const;
    bool CheckShape(int64_t index) const;

    const char* opName_ = "PanguEngramMhc";
    uint32_t rows_ = 0;
    uint32_t hidden_ = 0;
    uint32_t memoryWidth_ = 0;
    bool fp8Input_ = false;
    bool hasBlockNorm_ = false;
    float epsilon_ = 1e-6F;
    PanguEngramMhcHost::Route route_ = static_cast<PanguEngramMhcHost::Route>(UINT32_MAX);
    PanguEngramMhcHost::WorkspaceLayout workspace_{};
    uint64_t libWorkspaceSize_ = 0U;
    PanguEngramMhcTilingData* tilingData_ = context_->GetTilingData<PanguEngramMhcTilingData>();
};

bool PanguEngramMhcTilingBaseArch35::CheckDescriptor(int64_t index) const
{
    return context_->GetInputDesc(index) != nullptr && context_->GetInputShape(index) != nullptr;
}

bool PanguEngramMhcTilingBaseArch35::CheckShape(int64_t index) const
{
    const auto* shape = context_->GetInputShape(index);
    if (shape == nullptr) {
        return false;
    }
    const auto& storage = shape->GetStorageShape();
    for (size_t i = 0; i < storage.GetDimNum(); ++i) {
        if (storage.GetDim(i) <= 0) {
            return false;
        }
    }
    return true;
}

ge::graphStatus PanguEngramMhcTilingBaseArch35::ParseInputs()
{
    for (int64_t index = kResidualInput; index <= kPostGammaInput; ++index) {
        if (!CheckDescriptor(index) || !CheckShape(index)) {
            OP_LOGE(context_, "%s: input %ld has a missing descriptor or non-positive shape", opName_, index);
            return ge::GRAPH_FAILED;
        }
    }

    const auto& residual = context_->GetInputShape(kResidualInput)->GetStorageShape();
    const size_t rank = residual.GetDimNum();
    if (rank != 3U && rank != 4U) {
        OP_LOGE(context_, "%s: residual_in rank must be 3 or 4", opName_);
        return ge::GRAPH_FAILED;
    }
    const uint64_t flattenedRows = Product(residual, rank - 2U);
    if (flattenedRows == 0U || flattenedRows > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    rows_ = static_cast<uint32_t>(flattenedRows);
    if (residual.GetDim(rank - 2U) != PanguEngramMhcHost::kHeadCount) {
        OP_LOGE(context_, "%s: residual_in must have four streams", opName_);
        return ge::GRAPH_FAILED;
    }
    if (residual.GetDim(rank - 1U) <= 0 ||
        static_cast<uint64_t>(residual.GetDim(rank - 1U)) > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    hidden_ = static_cast<uint32_t>(residual.GetDim(rank - 1U));
    memoryWidth_ = hidden_ == PanguEngramMhcHost::kWaveHidden ? PanguEngramMhcHost::kWaveMemoryWidth
                                                              : PanguEngramMhcHost::kPanelMemoryWidth;

    const auto& hOut = context_->GetInputShape(kHOutInput)->GetStorageShape();
    const auto& hPost = context_->GetInputShape(kHPostInput)->GetStorageShape();
    const auto& hRes = context_->GetInputShape(kHResInput)->GetStorageShape();
    const auto& memory = context_->GetInputShape(kMemoryInput)->GetStorageShape();
    const auto& keyWeights = context_->GetInputShape(kKeyWeightsInput)->GetStorageShape();
    const auto& valueWeights = context_->GetInputShape(kValueWeightsInput)->GetStorageShape();
    const auto& keyGamma = context_->GetInputShape(kKeyGammaInput)->GetStorageShape();
    const auto& queryGamma = context_->GetInputShape(kQueryGammaInput)->GetStorageShape();
    const auto& postGamma = context_->GetInputShape(kPostGammaInput)->GetStorageShape();
    const auto* blockPostGammaDesc = context_->GetOptionalInputDesc(kBlockPostGammaInput);
    const auto* blockPostGammaStorage = context_->GetOptionalInputShape(kBlockPostGammaInput);
    if ((blockPostGammaDesc == nullptr) != (blockPostGammaStorage == nullptr)) {
        OP_LOGE(context_, "%s: optional block_post_gamma descriptor and shape must agree", opName_);
        return ge::GRAPH_FAILED;
    }
    hasBlockNorm_ = blockPostGammaDesc != nullptr;
    if (blockPostGammaStorage != nullptr) {
        const auto& blockPostGamma = blockPostGammaStorage->GetStorageShape();
        if (blockPostGamma.GetDimNum() != 1U ||
            blockPostGamma.GetDim(0) != static_cast<int64_t>(PanguEngramMhcHost::kHeadCount) * hidden_) {
            OP_LOGE(context_, "%s: block_post_gamma shape must be [4H]", opName_);
            return ge::GRAPH_FAILED;
        }
    }

    const auto prefixMatches = [&](const gert::Shape& shape, size_t tail) {
        if (shape.GetDimNum() != rank - 2U + tail) {
            return false;
        }
        for (size_t i = 0; i < rank - 2U; ++i) {
            if (shape.GetDim(i) != residual.GetDim(i)) {
                return false;
            }
        }
        return true;
    };
    if (!prefixMatches(hOut, 1U) || hOut.GetDim(rank - 2U) != hidden_ || !prefixMatches(hPost, 1U) ||
        hPost.GetDim(rank - 2U) != PanguEngramMhcHost::kHeadCount || !prefixMatches(hRes, 2U) ||
        hRes.GetDim(rank - 2U) != PanguEngramMhcHost::kHeadCount ||
        hRes.GetDim(rank - 1U) != PanguEngramMhcHost::kHeadCount || !prefixMatches(memory, 1U) ||
        memory.GetDim(rank - 2U) != memoryWidth_) {
        OP_LOGE(context_, "%s: prefix tensor shapes do not match residual_in", opName_);
        return ge::GRAPH_FAILED;
    }
    if (keyWeights.GetDimNum() != 3U || keyWeights.GetDim(0) != PanguEngramMhcHost::kHeadCount ||
        keyWeights.GetDim(1) != memoryWidth_ || keyWeights.GetDim(2) != hidden_ || valueWeights.GetDimNum() != 2U ||
        valueWeights.GetDim(0) != memoryWidth_ || valueWeights.GetDim(1) != hidden_ ||
        !SameShape(keyGamma, {4, static_cast<int64_t>(hidden_)}) ||
        !SameShape(queryGamma, {4, static_cast<int64_t>(hidden_)})) {
        OP_LOGE(context_, "%s: projection or gamma shape mismatch", opName_);
        return ge::GRAPH_FAILED;
    }
    if (postGamma.GetDimNum() != 1U || postGamma.GetDim(0) != static_cast<int64_t>(hidden_)) {
        OP_LOGE(context_, "%s: post_gamma shape mismatch", opName_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PanguEngramMhcTilingBaseArch35::CheckShapeAndDtype()
{
    if (context_->GetInputDesc(kResidualInput)->GetDataType() != ge::DT_BF16 ||
        context_->GetInputDesc(kHOutInput)->GetDataType() != ge::DT_BF16 ||
        context_->GetInputDesc(kHPostInput)->GetDataType() != ge::DT_FLOAT ||
        context_->GetInputDesc(kHResInput)->GetDataType() != ge::DT_FLOAT ||
        context_->GetInputDesc(kKeyGammaInput)->GetDataType() != ge::DT_BF16 ||
        context_->GetInputDesc(kQueryGammaInput)->GetDataType() != ge::DT_BF16 ||
        context_->GetOutputDesc(kOutput)->GetDataType() != ge::DT_BF16) {
        OP_LOGE(context_, "%s: fixed BF16/FP32 dtype contract failed", opName_);
        return ge::GRAPH_FAILED;
    }
    const auto memoryType = context_->GetInputDesc(kMemoryInput)->GetDataType();
    if ((memoryType != ge::DT_BF16 && memoryType != ge::DT_FLOAT8_E4M3FN) ||
        context_->GetInputDesc(kKeyWeightsInput)->GetDataType() != memoryType ||
        context_->GetInputDesc(kValueWeightsInput)->GetDataType() != memoryType) {
        OP_LOGE(context_, "%s: memory/key/value dtype must be one common BF16 or FP8 type", opName_);
        return ge::GRAPH_FAILED;
    }
    fp8Input_ = memoryType == ge::DT_FLOAT8_E4M3FN;
    const auto postType = context_->GetInputDesc(kPostGammaInput)->GetDataType();
    const bool panelGeometry = hidden_ == PanguEngramMhcHost::kPanelHidden;
    if ((panelGeometry && postType != ge::DT_FLOAT) || (!panelGeometry && postType != ge::DT_BF16)) {
        OP_LOGE(context_, "%s: post_gamma dtype does not match the selected geometry", opName_);
        return ge::GRAPH_FAILED;
    }
    if (hasBlockNorm_ && context_->GetOptionalInputDesc(kBlockPostGammaInput)->GetDataType() != ge::DT_FLOAT) {
        OP_LOGE(context_, "%s: block_post_gamma must be FP32", opName_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PanguEngramMhcTilingBaseArch35::GetPlatformInfo()
{
    auto* platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context_, "%s: platform info is null", opName_);
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const auto aic = platform.GetCoreNumAic();
    const auto aiv = platform.GetCoreNumAiv();
    aicoreParams_.aicNum = aic;
    libWorkspaceSize_ = platform.GetLibApiWorkSpaceSize();
    if (aic < PanguEngramMhcHost::kAicCount || aiv < PanguEngramMhcHost::kAivCount) {
        OP_LOGE(context_, "%s: AIC32/AIV64 resources are required", opName_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PanguEngramMhcTilingBaseArch35::GetShapeAttrsInfo()
{
    if (ParseInputs() != ge::GRAPH_SUCCESS || CheckShapeAndDtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* epsilonAttr = attrs->GetFloat(kEpsilonAttrIndex);
    epsilon_ = epsilonAttr == nullptr ? 1e-6F : *epsilonAttr;
    if (!std::isfinite(epsilon_) || epsilon_ != 1e-6F) {
        OP_LOGE(context_, "%s: epsilon is fixed at 1e-6", opName_);
        return ge::GRAPH_FAILED;
    }
    route_ = PanguEngramMhcHost::SelectRoute(rows_, hidden_, memoryWidth_, fp8Input_);
    if (static_cast<uint32_t>(route_) == UINT32_MAX) {
        OP_LOGE(context_, "%s: unsupported rows/geometry/route", opName_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PanguEngramMhcTilingBaseArch35::DoOpTiling()
{
    const uint32_t tileRows = PanguEngramMhcHost::TileRowsFor(rows_, route_);
    const uint32_t teamWidth = PanguEngramMhcHost::TeamWidthFor(rows_, route_);
    uint32_t activeAic = PanguEngramMhcHost::kAicCount;
    if (route_ == PanguEngramMhcHost::Route::kDynamicPanel ||
        route_ == PanguEngramMhcHost::Route::kDynamicWave) {
        activeAic = PanguEngramMhcHost::ActiveAicCount(rows_, teamWidth, false);
    }
    const uint32_t groupCount = PanguEngramMhcHost::GroupCount(rows_);
    tilingData_->rows = rows_;
    tilingData_->hidden = hidden_;
    tilingData_->memoryWidth = memoryWidth_;
    tilingData_->heads = PanguEngramMhcHost::kHeadCount;
    tilingData_->tileRows = tileRows;
    tilingData_->groupCount = groupCount;
    tilingData_->teamWidth = teamWidth;
    tilingData_->blockDim = activeAic;
    tilingData_->keyMode = static_cast<uint32_t>(route_);
    tilingData_->inputLayout = PanguEngramMhc::ND_LAYOUT;
    tilingData_->hasBlockNorm = hasBlockNorm_ ? 1U : 0U;
    tilingData_->epsilon = epsilon_;
    workspace_ = PanguEngramMhcHost::MakeWorkspaceLayout(rows_, hidden_, memoryWidth_, route_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PanguEngramMhcTilingBaseArch35::GetWorkspaceSize()
{
    if (workspace_.bytes > std::numeric_limits<uint64_t>::max() - libWorkspaceSize_) {
        return ge::GRAPH_FAILED;
    }
    workspaceSize_ = workspace_.bytes + libWorkspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PanguEngramMhcTilingBaseArch35::PostTiling()
{
    tilingData_->workspaceBytes = workspace_.bytes;
    context_->SetBlockDim(tilingData_->blockDim);
    size_t* workspaceSizes = context_->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

uint64_t PanguEngramMhcTilingBaseArch35::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint32_t>(route_), fp8Input_ ? 1U : 0U, hasBlockNorm_ ? 1U : 0U);
}

} // namespace

REGISTER_TILING_TEMPLATE("PanguEngramMhc", PanguEngramMhcTilingBaseArch35, 20);

} // namespace optiling
