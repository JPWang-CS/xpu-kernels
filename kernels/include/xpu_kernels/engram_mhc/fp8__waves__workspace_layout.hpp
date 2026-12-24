/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <xpu_kernels/engram_mhc/common__work_distribution.hpp>
#include <xpu_kernels/engram_mhc/common__workspace_plan.hpp>
#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define ENGRAM_LAYOUT_CALL __aicore__
#else
#define ENGRAM_LAYOUT_CALL
#endif

namespace Fp8Waves {

using Geometry = EngramGeometry::Wave;
constexpr uint32_t kMemoryWidth = Geometry::memoryWidth;
constexpr uint32_t kHiddenSize = Geometry::hidden;

// A wave always exposes the complete 32 AIC blocks.  The ownership width is
// selected from the number of 256-row groups still waiting:
//   16 groups -> two AIC per group;
//    8 groups -> four AIC per group;
//    4 groups -> eight AIC per group.
// Keeping the groups in this order lets the large, regular part use the
// lowest synchronization cost and leaves only the short tail to the wider
// teams.  The same rule is used by Cube and Vector.
ENGRAM_LAYOUT_CALL constexpr uint32_t ActiveOwners(uint64_t rows, uint64_t start)
{
    return EngramWorkDistribution::Fp8WaveTeamWidth(rows, start);
}

ENGRAM_LAYOUT_CALL constexpr uint32_t TeamWidth(uint64_t rows)
{
    return ActiveOwners(rows, 0U);
}

// This variant intentionally keeps one 256-row tile for every supported
// shape.  It avoids changing the AIC/AIV row mapping at the 1024-row point.
ENGRAM_LAYOUT_CALL constexpr uint32_t TileRows(uint64_t)
{
    return EngramWorkDistribution::kTileRows;
}

ENGRAM_LAYOUT_CALL constexpr uint32_t KeySplitJ(uint32_t h)
{
    return EngramWorkDistribution::KeySplitJ(h);
}

ENGRAM_LAYOUT_CALL inline EngramWorkspace::Layout MakeWorkspaceLayout(uint64_t rows, uint32_t h)
{
    return EngramWorkspace::Waves(rows, h);
}

} // namespace Fp8Waves
#undef ENGRAM_LAYOUT_CALL
