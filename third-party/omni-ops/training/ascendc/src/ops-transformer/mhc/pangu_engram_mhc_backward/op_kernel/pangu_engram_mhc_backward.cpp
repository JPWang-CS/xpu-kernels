/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/pangu_engram_mhc_backward_tiling_data.h"
#include "arch35/pangu_engram_mhc_backward_tiling_key.h"
#include "device.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace {

// The workspace is intentionally laid out once here rather than duplicated in
// both schedules.  The order matches WorkspaceBytes() in the host side:
// value projection, dHidden, gamma partials, then the key/temporary arena.
struct WorkspaceLayout {
    uint64_t proj;
    uint64_t dhidden;
    uint64_t partial;
    uint64_t acc;
};

__aicore__ inline WorkspaceLayout MakeWorkspaceLayout(uint32_t t, uint32_t h)
{
    WorkspaceLayout layout{};
    layout.proj = 0U;
    layout.dhidden = 2ULL * t * h;
    layout.partial = layout.dhidden + 4ULL * t * h * sizeof(uint16_t);
    // Per worker: 4 key, 4 query, 1 post, 4 block gamma rows and the post-gamma carry.
    layout.acc = layout.partial + 64ULL * 14ULL * h * sizeof(float);
    return layout;
}

template <uint32_t MODE>
__aicore__ inline void RunPanguEngramMhcBackward(
    GM_ADDR x, GM_ADDR ho, GM_ADDR hp, GM_ADDR hr, GM_ADDR mem, GM_ADDR wk, GM_ADDR wv, GM_ADDR kg, GM_ADDR qg,
    GM_ADDR pg, GM_ADDR dy, GM_ADDR hidden, GM_ADDR score, GM_ADDR gate, GM_ADDR key, GM_ADDR value, GM_ADDR mixed,
    GM_ADDR delta, GM_ADDR bg, GM_ADDR dx, GM_ADDR dho, GM_ADDR dhp, GM_ADDR dhr, GM_ADDR dmem, GM_ADDR dwk,
    GM_ADDR dwv, GM_ADDR dkg, GM_ADDR dqg, GM_ADDR dpg, GM_ADDR dbg, GM_ADDR workspace,
    const PanguEngramMhcBackwardTilingData& tiling
)
{
    const uint32_t t = tiling.t;
    const uint32_t h = tiling.h;
    const uint32_t k = tiling.k;
    const WorkspaceLayout layout = MakeWorkspaceLayout(t, h);
    GM_ADDR userWorkspace = workspace == nullptr ? nullptr : GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }

    Args args{
        x,
        ho,
        hp,
        hr,
        mem,
        wk,
        wv,
        kg,
        qg,
        pg,
        dy,
        hidden,
        score,
        gate,
        key,
        value,
        mixed,
        delta,
        bg,
        dx,
        dho,
        dhp,
        dhr,
        dmem,
        dwk,
        dwv,
        dkg,
        dqg,
        dpg,
        dbg,
        userWorkspace + layout.proj,
        userWorkspace + layout.dhidden,
        userWorkspace + layout.partial,
        userWorkspace + layout.acc,
        t,
        h,
        k,
        tiling.flags
    };
    PanguEngramMhcBackwardDevice::RunBackward<MODE>(args);
}

} // namespace

template <uint32_t MODE>
__global__ __aicore__ void pangu_engram_mhc_backward(
    GM_ADDR x, GM_ADDR ho, GM_ADDR hp, GM_ADDR hr, GM_ADDR mem, GM_ADDR wk, GM_ADDR wv, GM_ADDR kg, GM_ADDR qg,
    GM_ADDR pg, GM_ADDR dy, GM_ADDR hidden, GM_ADDR score, GM_ADDR gate, GM_ADDR key, GM_ADDR value, GM_ADDR mixed,
    GM_ADDR delta, GM_ADDR bg, GM_ADDR dx, GM_ADDR dho, GM_ADDR dhp, GM_ADDR dhr, GM_ADDR dmem, GM_ADDR dwk,
    GM_ADDR dwv, GM_ADDR dkg, GM_ADDR dqg, GM_ADDR dpg, GM_ADDR dbg, GM_ADDR workspace, GM_ADDR tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(PanguEngramMhcBackwardTilingData);
    GET_TILING_DATA_WITH_STRUCT(PanguEngramMhcBackwardTilingData, tilingData, tiling);
    RunPanguEngramMhcBackward<MODE>(
        x, ho, hp, hr, mem, wk, wv, kg, qg, pg, dy, hidden, score, gate, key, value, mixed, delta, bg, dx, dho, dhp,
        dhr, dmem, dwk, dwv, dkg, dqg, dpg, dbg, workspace, tilingData
    );
}
