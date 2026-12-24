/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PANGU_ENGRAM_MHC_BACKWARD_TILING_DATA_ARCH35_H
#define PANGU_ENGRAM_MHC_BACKWARD_TILING_DATA_ARCH35_H

#include <cstdint>

// Host/device ABI for PanguEngramMhcBackward.  Keep fields append-only: the
// record is copied verbatim into the generated tiling blob.
struct PanguEngramMhcBackwardTilingData {
    uint32_t t{0};
    uint32_t h{0};
    uint32_t k{0};
    uint32_t flags{0};   // bit 0: bg is present; bit 1: pg is FP32
    uint32_t keyMode{0}; // 0 BF16, 1 FP8 two-segment
    uint32_t blockDim{32};
    uint64_t workspaceBytes{0};
};

#endif
