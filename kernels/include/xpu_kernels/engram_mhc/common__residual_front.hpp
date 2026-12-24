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
#include <xpu_kernels/engram_mhc/common__vector_primitives.hpp>
#include <xpu_kernels/engram_mhc/common__compensated_rms.hpp>

namespace EngramFront {
using namespace AscendC;
using BF = bfloat16_t;
constexpr auto Up = engram_onchip::kCastB16ToB32;
constexpr auto Down = engram_onchip::kCastB32ToB16;

// The unnormalized path has no gamma DMA, square sum or scratch write.
__aicore__ inline void MixResidualRow(LocalTensor<BF> row, LocalTensor<float> coeff, uint32_t h)
{
    auto xp = (__ubuf__ BF*)row.GetPhyAddr();
    auto cp = (__ubuf__ float*)coeff.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<BF> b0, b1, b2, b3, bh, bo;
        Reg::RegTensor<float> x0, x1, x2, x3, ho, y0, w;
        for (uint16_t c = 0; c < static_cast<uint16_t>(h / 64U); ++c) {
            uint32_t col = c * 64;
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b0, xp + col);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b1, xp + h + col);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b2, xp + 2 * h + col);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b3, xp + 3 * h + col);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(bh, xp + 4 * h + col);
            Reg::Cast<float, BF, Up>(x0, b0, all);
            Reg::Cast<float, BF, Up>(x1, b1, all);
            Reg::Cast<float, BF, Up>(x2, b2, all);
            Reg::Cast<float, BF, Up>(x3, b3, all);
            Reg::Cast<float, BF, Up>(ho, bh, all);
            for (uint16_t j = 0; j < 4; ++j) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + 16 + j);
                Reg::Mul(y0, ho, w, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + j);
                Reg::MulAddDst(y0, x0, w, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + 4 + j);
                Reg::MulAddDst(y0, x1, w, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + 8 + j);
                Reg::MulAddDst(y0, x2, w, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + 12 + j);
                Reg::MulAddDst(y0, x3, w, all);
                Reg::Cast<BF, float, Down>(bo, y0, all);
                Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(xp + j * h + col, bo, all);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}

// Round MhcPost to BF16 before reducing all four streams into one RMS.
__aicore__ inline void MixAndNormalizeRow(
    LocalTensor<BF> row, LocalTensor<float> gamma, LocalTensor<float> coeff, LocalTensor<float> stat, uint32_t h,
    float epsilon
)
{
    auto xp = (__ubuf__ BF*)row.GetPhyAddr();
    auto gp = (__ubuf__ float*)gamma.GetPhyAddr();
    auto cp = (__ubuf__ float*)coeff.GetPhyAddr();
    auto sp = (__ubuf__ float*)stat.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<BF> b0, b1, b2, b3, bh, bo;
        Reg::RegTensor<float> x0, x1, x2, x3, ho, y0, y1, y2, y3, w, ss, z, inv, base, correction, plainSum;
        EngramRms::Start(ss, correction, plainSum, all);
        for (uint16_t c = 0; c < static_cast<uint16_t>(h / 64U); ++c) {
            uint32_t col = c * 64;
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b0, xp + col);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b1, xp + h + col);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b2, xp + 2 * h + col);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b3, xp + 3 * h + col);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(bh, xp + 4 * h + col);
            Reg::Cast<float, BF, Up>(x0, b0, all);
            Reg::Cast<float, BF, Up>(x1, b1, all);
            Reg::Cast<float, BF, Up>(x2, b2, all);
            Reg::Cast<float, BF, Up>(x3, b3, all);
            Reg::Cast<float, BF, Up>(ho, bh, all);
            for (uint16_t j = 0; j < 4; ++j) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + j);
                Reg::Mul(y0, x0, w, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + 4 + j);
                Reg::Mul(y1, x1, w, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + 8 + j);
                Reg::Mul(y2, x2, w, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + 12 + j);
                Reg::Mul(y3, x3, w, all);
                Reg::Add(y0, y0, y1, all);
                Reg::Add(y2, y2, y3, all);
                Reg::Add(y0, y0, y2, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, cp + 16 + j);
                Reg::Mul(y1, ho, w, all);
                Reg::Add(y0, y0, y1, all);
                Reg::Cast<BF, float, Down>(bo, y0, all);
                Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(xp + j * h + col, bo, all);
                Reg::Cast<float, BF, Up>(base, bo, all);
                Reg::Mul(z, base, base, all);
                EngramRms::Accumulate(ss, correction, plainSum, z, all);
            }
        }
        EngramRms::Finish(ss, correction, plainSum, inv, 4.f * h, epsilon, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(sp, inv, all);
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<BF> b, o;
        Reg::RegTensor<float> x, g, r;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(r, sp);
        for (uint16_t c = 0; c < static_cast<uint16_t>(4U * h / 64U); ++c) {
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b, xp + c * 64);
            Reg::Cast<float, BF, Up>(x, b, all);
            Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(g, gp + c * 64);
            Reg::Mul(x, x, r, all);
            Reg::Mul(x, x, g, all);
            Reg::Cast<BF, float, Down>(o, x, all);
            Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(xp + c * 64, o, all);
        }
    }
    PipeBarrier<PIPE_V>();
}
} // namespace EngramFront
