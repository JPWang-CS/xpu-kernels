/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "engram_mhc_workspace.h"
#include "arch35/pangu_engram_mhc_tiling_key.h"

#include "bf16/panels/workspace_layout.h"
#include "bf16/panels/residual_update.h"
#include "bf16/panels/panel_schedule.h"

#include "dynamic_key/block_norm/workspace_layout.h"
#include "dynamic_key/block_norm/projection.h"
#include "dynamic_key/block_norm/residual_update.h"

#include "dynamic_key/direct/workspace_layout.h"
#include "dynamic_key/direct/projection.h"
#include "dynamic_key/direct/residual_update.h"

#include "fp8/panels/workspace_layout.h"
#include "fp8/panels/residual_update.h"
#include "fp8/panels/panel_schedule.h"

#include "fp8/waves/workspace_layout.h"
#include "fp8/waves/projection.h"
#include "fp8/waves/residual_update.h"

using namespace AscendC;

namespace {

constexpr uint32_t kDynamicPanel = PanguEngramMhc::MODE_DYNAMIC_PANEL;
constexpr uint32_t kBf16Panels = PanguEngramMhc::MODE_BF16_PANELS;
constexpr uint32_t kDynamicWave = PanguEngramMhc::MODE_DYNAMIC_WAVE;
constexpr uint32_t kFp8Panels = PanguEngramMhc::MODE_FP8_PANELS;
constexpr uint32_t kFp8Waves = PanguEngramMhc::MODE_FP8_WAVES;

__aicore__ inline GM_ADDR ByteOffset(GM_ADDR base, uint64_t bytes)
{
    return base + bytes;
}

template <uint32_t MODE, bool FP8_INPUT, bool HAS_BLOCK_NORM, typename TilingT>
__aicore__ inline void PanguEngramMhcKernel(
    GM_ADDR residualIn, GM_ADDR hOut, GM_ADDR hPost, GM_ADDR hRes, GM_ADDR memory, GM_ADDR keyWeights,
    GM_ADDR valueWeights, GM_ADDR keyGamma, GM_ADDR queryGamma, GM_ADDR postGamma, GM_ADDR blockPostGamma,
    GM_ADDR residualOut,
    GM_ADDR workspace, const TilingT& tilingData
)
{
    static_assert(
        FP8_INPUT == (MODE == kFp8Panels || MODE == kFp8Waves), "PanguEngramMhc template key and input dtype disagree"
    );
    const uint64_t rows = tilingData.rows;
    const uint32_t h = tilingData.hidden;
    const uint32_t blocks = tilingData.blockDim;
    constexpr float kEpsilon = 1.0e-6F;
    if (blocks == 0U) {
        return;
    }

    if constexpr (MODE == kBf16Panels) {
        const auto variant = Bf16Panels::MakeWorkspaceLayout(rows, h);
        EngramWorkspace::InitializeSignals<true, false>(workspace, variant);
#if defined(__DAV_CUBE__)
        Bf16Panels::FourRegionCube(
            memory, keyWeights, valueWeights, ByteOffset(workspace, variant.keyCache),
            ByteOffset(workspace, variant.sharedValue), ByteOffset(workspace, variant.control),
            static_cast<uint32_t>(rows), h
        );
#elif defined(__DAV_VEC__)
        Bf16Panels::ResidualVector<HAS_BLOCK_NORM>(
            residualIn, hOut, hPost, hRes, blockPostGamma, keyGamma,
            queryGamma, postGamma, residualOut, workspace, ByteOffset(workspace, variant.control), rows, h, kEpsilon
        );
#endif
    } else if constexpr (MODE == kFp8Panels) {
        const auto variant = Fp8Panels::MakeWorkspaceLayout(rows, h);
        EngramWorkspace::InitializeSignals<true, false>(workspace, variant);
#if defined(__DAV_CUBE__)
        Fp8Panels::FourRegionCube(
            memory, keyWeights, valueWeights, ByteOffset(workspace, variant.keyCache),
            ByteOffset(workspace, variant.sharedValue), ByteOffset(workspace, variant.control),
            static_cast<uint32_t>(rows), h
        );
#elif defined(__DAV_VEC__)
        Fp8Panels::ResidualVector<HAS_BLOCK_NORM>(
            residualIn, hOut, hPost, hRes, blockPostGamma, keyGamma,
            queryGamma, postGamma, residualOut, workspace, ByteOffset(workspace, variant.control), rows, h, kEpsilon
        );
#endif
    } else if constexpr (MODE == kDynamicPanel) {
        const auto variant = DynamicPanel::MakeWorkspaceLayout(rows, h);
        EngramWorkspace::InitializeSignals<false, true>(workspace, variant);
#if defined(__DAV_CUBE__)
        DynamicPanel::ComputeProjections(
            memory, keyWeights, valueWeights, ByteOffset(workspace, variant.sharedValue),
            ByteOffset(workspace, variant.quantMemory), ByteOffset(workspace, variant.quantWeights),
            ByteOffset(workspace, variant.control), rows, h, blocks
        );
#elif defined(__DAV_VEC__)
        DynamicPanel::UpdateResidual<HAS_BLOCK_NORM>(
            residualIn, hOut, hPost, hRes, keyGamma, queryGamma, postGamma, blockPostGamma,
            ByteOffset(workspace, variant.sharedValue),
            residualOut, memory, keyWeights, workspace, ByteOffset(workspace, variant.control), rows, h, blocks,
            kEpsilon
        );
#endif
    } else if constexpr (MODE == kDynamicWave) {
        const auto variant = DynamicWave::MakeWorkspaceLayout(rows, h);
        EngramWorkspace::InitializeSignals<false, true>(workspace, variant);
#if defined(__DAV_CUBE__)
        DynamicWave::ComputeProjections(
            memory, keyWeights, valueWeights, ByteOffset(workspace, variant.sharedValue),
            ByteOffset(workspace, variant.quantMemory), ByteOffset(workspace, variant.quantWeights),
            ByteOffset(workspace, variant.control), rows, h, blocks
        );
#elif defined(__DAV_VEC__)
        DynamicWave::UpdateResidual<HAS_BLOCK_NORM>(
            residualIn, hOut, hPost, hRes, keyGamma, queryGamma, postGamma, blockPostGamma,
            ByteOffset(workspace, variant.sharedValue),
            residualOut, memory, keyWeights, workspace, ByteOffset(workspace, variant.control), rows, h, blocks,
            kEpsilon
        );
#endif
    } else if constexpr (MODE == kFp8Waves) {
        const auto variant = Fp8Waves::MakeWorkspaceLayout(rows, h);
        EngramWorkspace::InitializeSignals<false, false>(workspace, variant);
#if defined(__DAV_CUBE__)
        Fp8Waves::ComputeProjections(
            ByteOffset(workspace, variant.sharedValue), memory, keyWeights, valueWeights, rows, h, blocks
        );
#elif defined(__DAV_VEC__)
        Fp8Waves::UpdateResidual<HAS_BLOCK_NORM>(
            residualIn, hOut, hPost, hRes, keyGamma, queryGamma, postGamma, blockPostGamma,
            ByteOffset(workspace, variant.sharedValue),
            residualOut, workspace, rows, h, blocks, kEpsilon
        );
#endif
    }
}

} // namespace

template <uint32_t MODE, bool FP8_INPUT, bool HAS_BLOCK_NORM>
__global__ __aicore__ void pangu_engram_mhc(
    GM_ADDR residualIn, GM_ADDR hOut, GM_ADDR hPost, GM_ADDR hRes, GM_ADDR memory, GM_ADDR keyWeights,
    GM_ADDR valueWeights, GM_ADDR keyGamma, GM_ADDR queryGamma, GM_ADDR postGamma, GM_ADDR blockPostGamma,
    GM_ADDR residualOut,
    GM_ADDR workspace, GM_ADDR tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(PanguEngramMhcTilingData);
    GET_TILING_DATA_WITH_STRUCT(PanguEngramMhcTilingData, tilingData, tiling);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    PanguEngramMhcKernel<MODE, FP8_INPUT, HAS_BLOCK_NORM>(
        residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma, blockPostGamma, residualOut,
        userWorkspace, tilingData
    );
}
