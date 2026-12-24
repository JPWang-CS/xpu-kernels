/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PANGU_ENGRAM_MHC_BACKWARD_TILING_H
#define PANGU_ENGRAM_MHC_BACKWARD_TILING_H

#include <cstdint>
#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "../op_kernel/arch35/pangu_engram_mhc_backward_tiling_data.h"
#include "../op_kernel/arch35/pangu_engram_mhc_backward_tiling_key.h"

namespace optiling {
struct PanguEngramMhcBackwardCompileInfo {
    uint32_t aicNum{32};
    uint32_t aivNum{64};
};

// Workspace layout used by the device contract.  proj is only the BF16 value
// projection (2*T*H); key projection scratch lives in acc.
constexpr uint64_t WorkspaceBytes(uint32_t t, uint32_t h, uint32_t k, uint32_t mode)
{
    // Per worker: 4 key, 4 query, 1 post, 4 block gamma rows and the post-gamma carry.
    const uint64_t common = 2ULL * t * h + 4ULL * t * h * sizeof(uint16_t) + 64ULL * 14ULL * h * sizeof(float);
    switch (mode) {
    case PanguEngramMhcBackward::MODE_BF16:
        return common + 4ULL * t * h + static_cast<uint64_t>(t) * k + 4ULL * k * h;
    case PanguEngramMhcBackward::MODE_FP8_TWO_SEGMENT:
        return common + 4ULL * t * h;
    default:
        return 0;
    }
}
} // namespace optiling

#endif
