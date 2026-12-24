/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PANGU_ENGRAM_MHC_OP_HOST_TILING_H
#define PANGU_ENGRAM_MHC_OP_HOST_TILING_H

#include "../op_kernel/common/projection_geometry.h"
#include "../op_kernel/common/workspace_plan.h"
#include <cstdint>

#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/arch35/pangu_engram_mhc_tiling_data.h"
#include "../op_kernel/arch35/pangu_engram_mhc_tiling_key.h"

namespace optiling {

struct PanguEngramMhcCompileInfo {
    uint32_t aicNum = PanguEngramMhc::AIC_COUNT;
    uint32_t aivNum = PanguEngramMhc::AIV_COUNT;
    platform_ascendc::SocVersion socVersion{};
};

namespace PanguEngramMhcHost {

constexpr uint32_t kMinRows = EngramGeometry::kMinRows;
constexpr uint32_t kMaxRows = EngramGeometry::kMaxRows;
constexpr uint32_t kRowsAlignment = EngramGeometry::kRowAlignment;
constexpr uint32_t kHeadCount = 4U;
constexpr uint32_t kPanelHidden = EngramGeometry::Panel::hidden;
constexpr uint32_t kPanelMemoryWidth = EngramGeometry::Panel::memoryWidth;
constexpr uint32_t kWaveHidden = EngramGeometry::Wave::hidden;
constexpr uint32_t kWaveMemoryWidth = EngramGeometry::Wave::memoryWidth;
constexpr uint32_t kWorkspaceAlignment = 128U;
constexpr uint32_t kAicCount = 32U;
constexpr uint32_t kAivCount = 64U;

enum class Route : uint32_t {
    kDynamicPanel = PanguEngramMhc::MODE_DYNAMIC_PANEL,
    kBf16Panels = PanguEngramMhc::MODE_BF16_PANELS,
    kDynamicWave = PanguEngramMhc::MODE_DYNAMIC_WAVE,
    kFp8Panels = PanguEngramMhc::MODE_FP8_PANELS,
    kFp8Waves = PanguEngramMhc::MODE_FP8_WAVES,
};

using WorkspaceLayout = EngramWorkspace::Layout;

constexpr uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0U ? 0U : (value + divisor - 1U) / divisor;
}

constexpr uint32_t GroupCount(uint32_t rows)
{
    return static_cast<uint32_t>(CeilDiv(rows, 256U));
}

constexpr uint32_t DynamicTileRows(uint32_t rows)
{
    return GroupCount(rows) < 8U ? 128U : 256U;
}

constexpr uint32_t DynamicTeamWidth(uint32_t rows)
{
    return GroupCount(rows) <= 12U ? 4U : 2U;
}

constexpr uint32_t Fp8TeamWidth(uint32_t rows)
{
    const uint32_t groups = GroupCount(rows);
    return groups >= 16U ? 2U : (groups >= 8U ? 4U : 8U);
}

constexpr uint32_t ActiveAicCount(uint32_t rows, uint32_t teamWidth, bool fp8)
{
    if (fp8) {
        return kAicCount;
    }
    const uint32_t groups = static_cast<uint32_t>(CeilDiv(rows, DynamicTileRows(rows)));
    const uint32_t maxTeams = kAicCount / teamWidth;
    return (groups < maxTeams ? groups : maxTeams) * teamWidth;
}

constexpr bool IsPanelGeometry(uint32_t hidden)
{
    return hidden == kPanelHidden;
}

constexpr bool IsSupportedGeometry(uint32_t hidden, uint32_t memoryWidth)
{
    return (IsPanelGeometry(hidden) && memoryWidth == kPanelMemoryWidth) ||
           (hidden == kWaveHidden && memoryWidth == kWaveMemoryWidth);
}

constexpr bool IsSupportedRows(uint32_t rows)
{
    return rows >= kMinRows && rows <= kMaxRows && (rows % kRowsAlignment) == 0U;
}

// Select a supported route for the input shape and projection dtype.
constexpr Route SelectRoute(uint32_t rows, uint32_t hidden, uint32_t memoryWidth, bool fp8)
{
    if (!IsSupportedRows(rows) || !IsSupportedGeometry(hidden, memoryWidth)) {
        return static_cast<Route>(UINT32_MAX);
    }
    const bool panelGeometry = memoryWidth == kPanelMemoryWidth;
    if (fp8) {
        if (!panelGeometry && (rows % EngramGeometry::kWaveRowAlignment) != 0U) {
            return static_cast<Route>(UINT32_MAX);
        }
        return panelGeometry ? Route::kFp8Panels : Route::kFp8Waves;
    }
    if (!panelGeometry) {
        return Route::kDynamicWave;
    }

    const uint32_t groups = rows / 256U;
    const uint32_t tile = groups < 8U ? 128U : 256U;
    const uint32_t owners = groups <= 12U ? 4U : 2U;
    const uint32_t waves = static_cast<uint32_t>(CeilDiv((rows / tile) * owners, 32U));
    const double flat = 60.168 + 83.646 * static_cast<double>(groups);
    const double grouped =
        52.448 + static_cast<double>(waves) * (tile == 128U ? 353.175 : (owners == 4U ? 544.288 : 928.741));
    return flat < grouped ? Route::kBf16Panels : Route::kDynamicPanel;
}

constexpr bool IsFp8Route(Route route)
{
    return route == Route::kFp8Panels || route == Route::kFp8Waves;
}

constexpr bool IsAdaptiveRoute(Route route)
{
    return route == Route::kDynamicPanel || route == Route::kDynamicWave;
}

constexpr uint32_t TileRowsFor(uint32_t rows, Route route)
{
    if (route == Route::kFp8Waves || route == Route::kFp8Panels || route == Route::kBf16Panels) {
        return 256U;
    }
    if (IsAdaptiveRoute(route)) {
        return DynamicTileRows(rows);
    }
    return 0U;
}

constexpr uint32_t TeamWidthFor(uint32_t rows, Route route)
{
    if (route == Route::kFp8Waves) {
        return Fp8TeamWidth(rows);
    }
    if (route == Route::kBf16Panels) {
        return 4U;
    }
    if (route == Route::kFp8Panels) {
        return 1U;
    }
    return DynamicTeamWidth(rows);
}

constexpr WorkspaceLayout MakeWorkspaceLayout(uint32_t rows, uint32_t hidden, uint32_t memoryWidth, Route route)
{
    if (route == Route::kBf16Panels || route == Route::kFp8Panels) {
        return EngramWorkspace::Panels(rows, hidden);
    }
    if (route == Route::kFp8Waves) {
        return EngramWorkspace::Waves(rows, hidden);
    }
    return EngramWorkspace::Dynamic(rows, hidden, memoryWidth);
}

} // namespace PanguEngramMhcHost
} // namespace optiling

#endif // PANGU_ENGRAM_MHC_OP_HOST_TILING_H
