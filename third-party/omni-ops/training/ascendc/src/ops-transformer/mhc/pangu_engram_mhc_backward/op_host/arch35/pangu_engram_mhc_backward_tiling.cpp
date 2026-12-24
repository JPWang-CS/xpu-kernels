/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../pangu_engram_mhc_backward_tiling.h"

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
namespace Grad = PanguEngramMhcBackward;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kTile = 256;
constexpr uint32_t kMaxHidden = 7168;
constexpr uint32_t kBlockNorm = 1;
constexpr uint32_t kFloatPost = 2;
enum Input : size_t {
    X,
    H_OUT,
    H_POST,
    H_RES,
    MEMORY,
    KEY_WEIGHTS,
    VALUE_WEIGHTS,
    KEY_GAMMA,
    QUERY_GAMMA,
    POST_GAMMA,
    DY,
    HIDDEN,
    SCORE,
    GATE,
    KEY,
    VALUE,
    MIXED,
    DELTA,
    BLOCK_GAMMA
};

class BackwardTiling : public AiInfraOps::Transformer::OpTiling::TilingBase {
  public:
    explicit BackwardTiling(gert::TilingContext* ctx) : AiInfraOps::Transformer::OpTiling::TilingBase(ctx) {}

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
    uint64_t GetTilingKey() const override
    {
        return GET_TPL_TILING_KEY(mode_);
    }
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

  private:
    bool Match(Input index, ge::DataType type, std::initializer_list<int64_t> tail, bool batched = true) const;
    bool CheckInputs(ge::DataType projection, ge::DataType post) const;
    bool ParseDimensions();
    uint32_t rows_ = 0;
    uint32_t hidden_ = 0;
    uint32_t width_ = 0;
    uint32_t flags_ = 0;
    uint32_t mode_ = 0;
    uint64_t libBytes_ = 0;
    uint64_t userBytes_ = 0;
};

ge::graphStatus BackwardTiling::GetPlatformInfo()
{
    auto* info = context_->GetPlatformInfo();
    if (info == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(info);
    aicoreParams_.aicNum = platform.GetCoreNumAic();
    if (aicoreParams_.aicNum < Grad::BLOCK_DIM || platform.GetCoreNumAiv() < 2U * Grad::BLOCK_DIM) {
        OP_LOGE(context_, "PanguEngramMhcBackward requires 32 AIC and 64 AIV.");
        return ge::GRAPH_FAILED;
    }
    libBytes_ = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

bool BackwardTiling::Match(Input index, ge::DataType type, std::initializer_list<int64_t> tail, bool batched) const
{
    const auto* desc = context_->GetInputDesc(index);
    const auto* input = context_->GetInputShape(index);
    if (desc == nullptr || input == nullptr || desc->GetDataType() != type) {
        return false;
    }
    const auto& actual = input->GetStorageShape();
    const auto& x = context_->GetInputShape(X)->GetStorageShape();
    const size_t prefix = batched ? x.GetDimNum() - 2U : 0U;
    if (actual.GetDimNum() != prefix + tail.size()) {
        return false;
    }
    size_t i = 0;
    for (; i < prefix; ++i) {
        if (actual.GetDim(i) != x.GetDim(i)) {
            return false;
        }
    }
    for (const auto d : tail) {
        if (actual.GetDim(i++) != d) {
            return false;
        }
    }
    return true;
}

bool BackwardTiling::ParseDimensions()
{
    if (context_->GetInputShape(X) == nullptr || context_->GetInputShape(MEMORY) == nullptr) {
        return false;
    }
    const auto& x = context_->GetInputShape(X)->GetStorageShape();
    const auto& memory = context_->GetInputShape(MEMORY)->GetStorageShape();
    const auto rank = x.GetDimNum();
    if ((rank != 3U && rank != 4U) || memory.GetDimNum() != rank - 1U) {
        return false;
    }
    const int64_t h = x.GetDim(rank - 1U);
    const int64_t k = memory.GetDim(rank - 2U);
    constexpr uint64_t limit = std::numeric_limits<uint32_t>::max();
    if (h <= 0 || h > kMaxHidden || k <= 0 || h % kTile != 0 || k % kTile != 0 ||
        static_cast<uint64_t>(k) > limit / kStreams / h) {
        return false;
    }
    uint64_t t = 1;
    for (size_t i = 0; i < rank - 2U; ++i) {
        if (x.GetDim(i) <= 0 || static_cast<uint64_t>(x.GetDim(i)) > limit / t) {
            return false;
        }
        t *= x.GetDim(i);
    }
    // Offsets within acc include both gradient planes and the converted operands.
    if (t % kTile != 0 || t > limit / kStreams / h || t > limit / k ||
        kStreams * t * h + 2ULL * t * k + 4ULL * k * h > limit) {
        return false;
    }
    rows_ = static_cast<uint32_t>(t);
    hidden_ = static_cast<uint32_t>(h);
    width_ = static_cast<uint32_t>(k);
    return true;
}

bool BackwardTiling::CheckInputs(ge::DataType projection, ge::DataType post) const
{
    const int64_t h = hidden_;
    const int64_t k = width_;
    const auto mixture = (flags_ & kBlockNorm) != 0U ? ge::DT_FLOAT : ge::DT_BF16;
    for (Input idx : {X, DY, HIDDEN, KEY, DELTA}) {
        if (!Match(idx, ge::DT_BF16, {kStreams, h})) {
            return false;
        }
    }
    return Match(H_OUT, ge::DT_BF16, {h}) && Match(H_POST, ge::DT_FLOAT, {kStreams}) &&
           Match(H_RES, ge::DT_FLOAT, {kStreams, kStreams}) && Match(MEMORY, projection, {k}) &&
           Match(KEY_WEIGHTS, projection, {kStreams, k, h}, false) && Match(VALUE_WEIGHTS, projection, {k, h}, false) &&
           Match(KEY_GAMMA, ge::DT_BF16, {kStreams, h}, false) &&
           Match(QUERY_GAMMA, ge::DT_BF16, {kStreams, h}, false) && Match(POST_GAMMA, post, {h}, false) &&
           Match(SCORE, ge::DT_FLOAT, {kStreams}) && Match(GATE, ge::DT_FLOAT, {kStreams}) &&
           Match(VALUE, ge::DT_BF16, {h}) && Match(MIXED, mixture, {kStreams, h});
}

ge::graphStatus BackwardTiling::GetShapeAttrsInfo()
{
    if (!ParseDimensions() || context_->GetInputDesc(MEMORY) == nullptr ||
        context_->GetInputDesc(POST_GAMMA) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto projection = context_->GetInputDesc(MEMORY)->GetDataType();
    const auto post = context_->GetInputDesc(POST_GAMMA)->GetDataType();
    const auto* bg = context_->GetOptionalInputShape(BLOCK_GAMMA);
    const auto* desc = context_->GetOptionalInputDesc(BLOCK_GAMMA);
    if ((bg == nullptr) != (desc == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    if (bg != nullptr && (desc->GetDataType() != ge::DT_FLOAT || bg->GetStorageShape().GetDimNum() != 1U ||
                          bg->GetStorageShape().GetDim(0) != kStreams * hidden_)) {
        return ge::GRAPH_FAILED;
    }
    flags_ = (bg != nullptr ? kBlockNorm : 0U) | (post == ge::DT_FLOAT ? kFloatPost : 0U);
    if ((projection != ge::DT_BF16 && projection != ge::DT_FLOAT8_E4M3FN) ||
        (post != ge::DT_BF16 && post != ge::DT_FLOAT) || !CheckInputs(projection, post)) {
        OP_LOGE(context_, "Invalid input shape or dtype for PanguEngramMhcBackward.");
        return ge::GRAPH_FAILED;
    }
    mode_ = Grad::MODE_BF16;
    if (projection == ge::DT_FLOAT8_E4M3FN) {
        mode_ = Grad::MODE_FP8_TWO_SEGMENT;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BackwardTiling::DoOpTiling()
{
    auto* data = context_->GetTilingData<PanguEngramMhcBackwardTilingData>();
    if (data == nullptr) {
        return ge::GRAPH_FAILED;
    }
    userBytes_ = WorkspaceBytes(rows_, hidden_, width_, mode_);
    data->t = rows_;
    data->h = hidden_;
    data->k = width_;
    data->flags = flags_;
    data->keyMode = mode_;
    data->blockDim = Grad::BLOCK_DIM;
    data->workspaceBytes = userBytes_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BackwardTiling::GetWorkspaceSize()
{
    if (userBytes_ > std::numeric_limits<uint64_t>::max() - libBytes_) {
        return ge::GRAPH_FAILED;
    }
    workspaceSize_ = userBytes_ + libBytes_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BackwardTiling::PostTiling()
{
    auto* sizes = context_->GetWorkspaceSizes(1);
    if (sizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context_->SetBlockDim(Grad::BLOCK_DIM);
    sizes[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}
} // namespace

REGISTER_TILING_TEMPLATE("PanguEngramMhcBackward", BackwardTiling, 20);
} // namespace optiling
