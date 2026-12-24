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
#include <xpu_kernels/engram_mhc/common__projection_geometry.hpp>

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define ENGRAM_TILING_CALL __aicore__
#else
#define ENGRAM_TILING_CALL
#endif

namespace EngramWorkDistribution {

constexpr uint32_t kCoreCount = 32U;
using EngramGeometry::kMaxRows;
using EngramGeometry::kMinRows;
using EngramGeometry::kRowAlignment;
constexpr uint32_t kShortTileRows = 128U;
constexpr uint32_t kTileRows = 256U;

ENGRAM_TILING_CALL constexpr uint64_t DivUp(uint64_t value, uint64_t divisor)
{
    return (value + divisor - 1U) / divisor;
}

ENGRAM_TILING_CALL constexpr uint32_t GroupCount(uint64_t rows, uint32_t tileRows)
{
    return static_cast<uint32_t>(DivUp(rows, tileRows));
}

// Four-to-seven 256-row work groups use a 128-row tile.  Eight-to-twelve
// groups use the regular 256-row tile; longer work uses the same tile with a
// two-core team.  This keeps the short-input mapping as a range policy.
ENGRAM_TILING_CALL constexpr uint32_t DynamicBf16TileRows(uint64_t rows)
{
    return GroupCount(rows, kTileRows) < 8U ? kShortTileRows : kTileRows;
}

ENGRAM_TILING_CALL constexpr uint32_t DynamicBf16TeamWidth(uint64_t rows)
{
    const uint32_t largeGroups = GroupCount(rows, kTileRows);
    return largeGroups <= 12U ? 4U : 2U;
}

ENGRAM_TILING_CALL constexpr uint32_t Fp8WaveTeamWidth(uint64_t rows, uint64_t startGroup)
{
    const uint64_t groups = DivUp(rows, kTileRows);
    const uint64_t remaining = groups > startGroup ? groups - startGroup : 0U;
    return remaining >= 16U ? 2U : (remaining >= 8U ? 4U : 8U);
}

ENGRAM_TILING_CALL constexpr uint32_t KeySplitJ(uint32_t hidden)
{
    const uint32_t panels = hidden / kTileRows;
    if (panels == EngramGeometry::Panel::hidden / kTileRows) {
        return 4U;
    }
    return panels / 2U;
}

} // namespace EngramWorkDistribution

#undef ENGRAM_TILING_CALL
