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

#include "common/args.h"
#include "kernel_operator.h"

#include "kernel_struct_fixpipe.h"

using namespace AscendC;

#if defined(__DAV_CUBE__)
#include "common/group_panel.h"
#include "bf16/cube.h"
#include "fp8_dual/cube.h"
#elif defined(__DAV_VEC__)
#include "common/vec_primitives.h"
#include "bf16/gate.h"
#include "fp8_dual/gate.h"
#include "common/tail.h"
#include "common/finish.h"
#endif

namespace PanguEngramMhcBackwardDevice {

constexpr uint32_t MODE_BF16 = 0U;
constexpr uint32_t MODE_FP8_TWO_SEGMENT = 1U;

template <uint32_t MODE> __aicore__ inline void RunBackward(const Args& args)
{
#if defined(__DAV_CUBE__)
    if constexpr (MODE == MODE_BF16) {
        Bf16Backward::GradCubeBf16 cube;
        cube.Init();
        cube.Run(args);
    } else if constexpr (MODE == MODE_FP8_TWO_SEGMENT) {
        Fp8DualBackward::GradCubeFp8Dual cube;
        cube.Init();
        cube.Run(args);
    }
#elif defined(__DAV_VEC__)
    const uint32_t worker = GetBlockIdx();
    if constexpr (MODE == MODE_BF16) {
        Bf16Backward::GateBf16(args, worker);
    } else if constexpr (MODE == MODE_FP8_TWO_SEGMENT) {
        Fp8DualBackward::GateFp8Dual(args, worker);
    }
    PipeBarrier<PIPE_ALL>();
    Tail(args, worker);
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    Finish(args, worker);
#endif
}

} // namespace PanguEngramMhcBackwardDevice
