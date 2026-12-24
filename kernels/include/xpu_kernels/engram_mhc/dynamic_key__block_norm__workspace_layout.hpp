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

namespace DynamicPanel {

using Geometry = EngramGeometry::Panel;
constexpr uint32_t kMemoryWidth = Geometry::memoryWidth;
constexpr uint32_t kHiddenSize = Geometry::hidden;

ENGRAM_LAYOUT_CALL constexpr uint32_t TileRows(uint64_t rows)
{
    return EngramWorkDistribution::DynamicBf16TileRows(rows);
}
ENGRAM_LAYOUT_CALL constexpr uint32_t TeamWidth(uint64_t rows)
{
    return EngramWorkDistribution::DynamicBf16TeamWidth(rows);
}

ENGRAM_LAYOUT_CALL constexpr uint32_t KeySplitJ(uint32_t h)
{
    return EngramWorkDistribution::KeySplitJ(h);
}

ENGRAM_LAYOUT_CALL inline EngramWorkspace::Layout MakeWorkspaceLayout(uint64_t rows, uint32_t h)
{
    return EngramWorkspace::Dynamic(rows, h, kMemoryWidth);
}

} // namespace DynamicPanel
#undef ENGRAM_LAYOUT_CALL
