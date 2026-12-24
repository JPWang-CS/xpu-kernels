/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PANGU_GEMM_SYRK_TILING_DATA_H_
#define PANGU_GEMM_SYRK_TILING_DATA_H_

#include <cstdint>

struct PanguGemmSyrkTilingData {
    int32_t batches;
    int32_t rows;
    int32_t reduce;
    int32_t cores;
    int32_t trans;
    int32_t mirror;
    int32_t tile;
    int32_t stride;
    int32_t baseK;
    int32_t kL1;
    int32_t isHf32;
    uint16_t assumeSymmetricA;
    uint16_t roundRobin;
    int32_t sameView;
    int32_t inplace;
    float alpha;
    float beta;
};

#endif // PANGU_GEMM_SYRK_TILING_DATA_H_
