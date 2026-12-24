/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PANGU_ENGRAM_MHC_TILING_DATA_ARCH35_H
#define PANGU_ENGRAM_MHC_TILING_DATA_ARCH35_H

#include <cstdint>

/*
 * The order is intentional.  The kernel reads this record directly from the
 * generated tiling blob; keep new fields appended rather than inserting them
 * between existing fields.
 *
 * rows is the flattened token count.  workspaceBytes is the complete
 * allocation size.  AIC/AIV capacity is represented by blockDim (the number
 * of logical mixed AIC/AIV blocks launched for the selected schedule).
 */
struct PanguEngramMhcTilingData {
    uint32_t rows;
    uint32_t hidden;
    uint32_t memoryWidth;
    uint32_t heads;
    uint32_t tileRows;
    uint32_t groupCount;
    uint32_t teamWidth;
    uint32_t blockDim;
    uint32_t keyMode;
    uint32_t inputLayout;
    uint32_t hasBlockNorm;
    float epsilon;
    uint64_t workspaceBytes;
};

#endif // PANGU_ENGRAM_MHC_TILING_DATA_ARCH35_H
