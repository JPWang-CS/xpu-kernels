/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PANGU_ENGRAM_MHC_BACKWARD_TILING_KEY_ARCH35_H
#define PANGU_ENGRAM_MHC_BACKWARD_TILING_KEY_ARCH35_H

#include "ascendc/host_api/tiling/template_argument.h"
#include "pangu_engram_mhc_backward_tiling_data.h"

namespace PanguEngramMhcBackward {
constexpr uint32_t MODE_BF16 = 0U;
constexpr uint32_t MODE_FP8_TWO_SEGMENT = 1U;
constexpr uint32_t BLOCK_DIM = 32U;
}

ASCENDC_TPL_ARGS_DECL(
    PanguEngramMhcBackward,
    ASCENDC_TPL_UINT_DECL(MODE, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST,
                          0, 1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST,
                                              0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(PanguEngramMhcBackwardTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST,
                                              1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(PanguEngramMhcBackwardTilingData)));

#endif
