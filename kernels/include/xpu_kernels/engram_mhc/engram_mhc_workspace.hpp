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

#include <kernel_operator.h>
#include <cstdint>

#include <xpu_kernels/engram_mhc/common__workspace_plan.hpp>

namespace EngramWorkspace {
using namespace AscendC;

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
__aicore__ inline void FlushRange(__gm__ volatile uint32_t* ptr, uint32_t words)
{
    for (uint32_t i = 0U; i < words; i += 32U) {
        dcci(
            reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ uint32_t*>(ptr + i)), cache_line_t::SINGLE_CACHE_LINE,
            dcci_dst_t::CACHELINE_OUT
        );
    }
}

// A writer clears only its own slots. The launch barrier prevents readers
// from observing completion flags left by an earlier workspace allocation.
template <bool IsPanel, bool IsDynamic>
__aicore__ inline void InitializeSignals(GM_ADDR workspace, const Layout& layout)
{
    const uint32_t id = GetBlockIdx();
#if defined(__DAV_VEC__)
    if constexpr (!IsPanel) {
        auto flags = reinterpret_cast<__gm__ volatile uint32_t*>(workspace + layout.epochAck);
        constexpr uint32_t slots = IsDynamic ? 1U : kWaveSlots;
        for (uint32_t wave = 0; wave < slots; ++wave) {
            auto local = flags + wave * kFlagStride + id * kFlagWords;
            for (uint32_t i = 0; i < kFlagWords; ++i) {
                local[i] = 0U;
            }
            FlushRange(local, kFlagWords);
        }
    }
    constexpr bool hasControl = IsDynamic;
#else
    constexpr bool hasControl = IsPanel;
#endif
    if constexpr (hasControl) {
        auto control = reinterpret_cast<__gm__ volatile uint32_t*>(workspace + layout.control) + id * kControlWords;
        for (uint32_t i = 0; i < kControlWords; ++i) {
            control[i] = 0U;
        }
        FlushRange(control, kControlWords);
    }
    AscendC::SyncAll<false>();
}
#endif

} // namespace EngramWorkspace
