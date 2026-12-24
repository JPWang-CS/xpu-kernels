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

#include "kernel_operator.h"

// Device-side ABI shared by both projection types.
// The optional block-post gamma input is deliberately placed after delta so
// that it follows the public operator input order.  When it is absent, bg is
// nullptr and dbg is an empty FP32 output tensor.
struct Args {
    GM_ADDR x;
    GM_ADDR ho;
    GM_ADDR hp;
    GM_ADDR hr;
    GM_ADDR mem;
    GM_ADDR wk;
    GM_ADDR wv;
    GM_ADDR kg;
    GM_ADDR qg;
    GM_ADDR pg;
    GM_ADDR dy;
    GM_ADDR hidden;
    GM_ADDR score;
    GM_ADDR gate;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR mixed;
    GM_ADDR delta;
    GM_ADDR bg;
    GM_ADDR dx;
    GM_ADDR dho;
    GM_ADDR dhp;
    GM_ADDR dhr;
    GM_ADDR dmem;
    GM_ADDR dwk;
    GM_ADDR dwv;
    GM_ADDR dkg;
    GM_ADDR dqg;
    GM_ADDR dpg;
    GM_ADDR dbg;
    GM_ADDR proj;
    GM_ADDR dhidden;
    GM_ADDR partial;
    GM_ADDR acc;
    uint32_t t;
    uint32_t h;
    uint32_t k;
    uint32_t flags;
};

constexpr uint32_t ENGRAM_HAS_BLOCK_NORM = 1U;
constexpr uint32_t ENGRAM_POST_GAMMA_FP32 = 2U;
