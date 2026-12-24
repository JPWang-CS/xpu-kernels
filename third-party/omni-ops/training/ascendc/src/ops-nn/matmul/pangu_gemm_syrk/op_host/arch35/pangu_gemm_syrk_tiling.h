/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PANGU_GEMM_SYRK_TILING_H_
#define PANGU_GEMM_SYRK_TILING_H_

#include <cstdint>

namespace optiling::pangu_gemm_syrk {

enum InputIndex : uint32_t {
    INPUT_A = 0,
    INPUT_C = 1,
};

enum OutputIndex : uint32_t {
    OUTPUT_OUT = 0,
};

enum AttrIndex : uint32_t {
    ATTR_TRANSPOSE_A = 0,
    ATTR_ASSUME_SYMMETRIC_A = 1,
    ATTR_ALPHA = 2,
    ATTR_BETA = 3,
    ATTR_SAME_VIEW = 4,
    ATTR_INPLACE = 5,
};

constexpr uint64_t TILING_KEY = 0;
constexpr int32_t MIX_AIC_AIV_RATIO = 2;
constexpr int32_t BASE_K_BF16_FP16 = 64;
constexpr int32_t BASE_K_FP32 = 32;
constexpr int32_t KL1_BF16_128 = 128;
constexpr int32_t KL1_BF16_256 = 256;
constexpr int32_t KL1_FP16 = 128;
constexpr int32_t KL1_FP32 = 64;
constexpr int32_t TILE_FP16 = 128;
constexpr int32_t TILE_FP32 = 128;
constexpr int32_t TILE_BF16_256 = 256;
constexpr int32_t TILE_BF16_240 = 240;
constexpr int32_t TILE_BF16_224 = 224;
constexpr int32_t TILE_BF16_192 = 192;
constexpr int32_t TILE_BF16_176 = 176;

} // namespace optiling::pangu_gemm_syrk

#endif // PANGU_GEMM_SYRK_TILING_H_
