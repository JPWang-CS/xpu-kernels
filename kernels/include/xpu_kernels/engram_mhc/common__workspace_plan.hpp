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

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define ENGRAM_PLAN_CALL __aicore__
#else
#define ENGRAM_PLAN_CALL
#endif

namespace EngramWorkspace {

constexpr uint32_t kControlWords = 32U; // Separate writers by one 128-byte cache line.
constexpr uint32_t kFlagWords = 64U;
constexpr uint32_t kFlagStride = 64U * kFlagWords;
constexpr uint32_t kWaveSlots = 4U;
constexpr uint32_t kStreams = 4U;
constexpr uint32_t kMaxCores = 32U;
constexpr uint32_t kMaxLanes = 2U * kMaxCores;

// All offsets are bytes relative to the user workspace. Tiling accepts whole
// groups of 256 rows, so each tensor below starts on a 128-byte boundary.
struct Layout {
    uint64_t bytes = 0;
    uint64_t hidden = 0;
    uint64_t sharedValue = 0;
    uint64_t keyCache = 0;
    uint64_t stats = 0;
    uint64_t epochAck = 0;
    uint64_t quantMemory = 0;
    uint64_t quantWeights = 0;
    uint64_t control = 0;
};

ENGRAM_PLAN_CALL constexpr Layout Panels(uint64_t rows, uint32_t h)
{
    Layout layout{};
    // AIC publishes the completed row group after all five projections reach GM.
    layout.keyCache = rows * h * sizeof(uint16_t);
    layout.control = layout.keyCache * (1U + kStreams);
    layout.bytes = layout.control + kMaxCores * kControlWords * sizeof(uint32_t);
    return layout;
}

ENGRAM_PLAN_CALL constexpr Layout Teams(uint64_t rows, uint32_t h, uint32_t slots)
{
    Layout layout{};
    layout.sharedValue = rows * kStreams * h * sizeof(uint16_t);
    layout.stats = layout.sharedValue + rows * h * sizeof(uint16_t);
    // Four partial-statistic buffers, 24 FP32 elements per row.
    layout.epochAck = layout.stats + rows * 4U * 24U * sizeof(float);
    layout.bytes = layout.epochAck + slots * kFlagStride * sizeof(uint32_t);
    return layout;
}

ENGRAM_PLAN_CALL constexpr Layout Dynamic(uint64_t rows, uint32_t h, uint32_t memoryWidth)
{
    Layout layout = Teams(rows, h, 1U);
    layout.quantMemory = layout.bytes;
    layout.quantWeights = layout.quantMemory + rows * memoryWidth;
    layout.control = layout.quantWeights + static_cast<uint64_t>(kStreams) * memoryWidth * h;
    layout.bytes = layout.control + kMaxLanes * kControlWords * sizeof(uint32_t);
    return layout;
}

ENGRAM_PLAN_CALL constexpr Layout Waves(uint64_t rows, uint32_t h)
{
    // The caller supplies both FP8 operands. Each wave has independent flags.
    return Teams(rows, h, kWaveSlots);
}

} // namespace EngramWorkspace

#undef ENGRAM_PLAN_CALL
