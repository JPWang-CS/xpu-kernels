/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PANGU_ENGRAM_MHC_TILING_KEY_ARCH35_H
#define PANGU_ENGRAM_MHC_TILING_KEY_ARCH35_H

#include <cstdint>

#include "ascendc/host_api/tiling/template_argument.h"
#include "pangu_engram_mhc_tiling_data.h"

namespace PanguEngramMhc {

// Keep these values stable: they are written into keyMode in tiling data and
// are also the first template argument of the generated kernel key.
constexpr uint32_t MODE_DYNAMIC_PANEL = 0U;
constexpr uint32_t MODE_BF16_PANELS = 1U;
constexpr uint32_t MODE_DYNAMIC_WAVE = 2U;
constexpr uint32_t MODE_FP8_PANELS = 4U;
constexpr uint32_t MODE_FP8_WAVES = 5U;

constexpr uint32_t HEADS = 4U;
constexpr uint32_t AIC_COUNT = 32U;
constexpr uint32_t AIV_COUNT = 64U;
constexpr uint32_t ND_LAYOUT = 0U;

}  // namespace PanguEngramMhc

ASCENDC_TPL_ARGS_DECL(
    PanguEngramMhc,
    ASCENDC_TPL_UINT_DECL(MODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST,
                          0, 1, 2, 4, 5),
    ASCENDC_TPL_BOOL_DECL(FP8_INPUT, 0, 1),
    ASCENDC_TPL_BOOL_DECL(HAS_BLOCK_NORM, 0, 1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 0),
                         ASCENDC_TPL_BOOL_SEL(FP8_INPUT, 0), ASCENDC_TPL_BOOL_SEL(HAS_BLOCK_NORM, 0, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(PanguEngramMhcTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 1),
                         ASCENDC_TPL_BOOL_SEL(FP8_INPUT, 0), ASCENDC_TPL_BOOL_SEL(HAS_BLOCK_NORM, 0, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(PanguEngramMhcTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 2),
                         ASCENDC_TPL_BOOL_SEL(FP8_INPUT, 0), ASCENDC_TPL_BOOL_SEL(HAS_BLOCK_NORM, 0, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(PanguEngramMhcTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 4),
                         ASCENDC_TPL_BOOL_SEL(FP8_INPUT, 1), ASCENDC_TPL_BOOL_SEL(HAS_BLOCK_NORM, 0, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(PanguEngramMhcTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 5),
                         ASCENDC_TPL_BOOL_SEL(FP8_INPUT, 1), ASCENDC_TPL_BOOL_SEL(HAS_BLOCK_NORM, 0, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(PanguEngramMhcTilingData)));

#endif  // PANGU_ENGRAM_MHC_TILING_KEY_ARCH35_H
