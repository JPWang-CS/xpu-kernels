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
#include <xpu_kernels/engram_mhc_backward/common__compensated_rms.hpp>

using namespace AscendC;

namespace bgv {
using BF = bfloat16_t;
using F8 = fp8_e5m2_t;
constexpr MicroAPI::CastTrait ToEight = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT
};
constexpr Reg::CastTrait Up = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN
};
constexpr Reg::CastTrait Down = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT
};

__aicore__ inline void In()
{
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
}

__aicore__ inline void Out()
{
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
}
} // namespace bgv

#define GB_READ(r, p)                                                                                                  \
    Reg::LoadAlign<bgv::BF, Reg::LoadDist::DIST_UNPACK_B16>(br, p);                                                    \
    Reg::Cast<float, bgv::BF, bgv::Up>(r, br, all)
#define GB_WRITE(p, r)                                                                                                 \
    Reg::Cast<bgv::BF, float, bgv::Down>(br, r, all);                                                                  \
    Reg::StoreAlign<bgv::BF, Reg::StoreDist::DIST_PACK_B32>(p, br, all)
