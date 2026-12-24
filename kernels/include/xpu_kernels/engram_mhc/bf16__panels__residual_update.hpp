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
#include <xpu_kernels/engram_mhc/common__residual_front.hpp>
#include <xpu_kernels/engram_mhc/bf16__panels__workspace_layout.hpp>
namespace Bf16Panels {
using namespace AscendC;
using BF = bfloat16_t;
constexpr Reg::CastTrait Up = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN
};
constexpr Reg::CastTrait Down = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT
};

__aicore__ inline void FlushWord(__gm__ volatile uint32_t* p)
{
    __asm__ __volatile__("" ::: "memory");
    dcci((__gm__ uint64_t*)p, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    __asm__ __volatile__("" ::: "memory");
}

// Training: FP32 normalization, gate and dot product. Round the norm output before Add.

#define AS_BF16(reg)                                                                                                   \
    do {                                                                                                               \
        Reg::Cast<BF, float, Down>(tmpB, reg, all);                                                                    \
        Reg::Cast<float, BF, Up>(reg, tmpB, all);                                                                      \
    } while (0)
__aicore__ inline void SourceGate(
    LocalTensor<BF> key, LocalTensor<BF> query, LocalTensor<BF> keyGamma, LocalTensor<BF> queryGamma,
    LocalTensor<float> stats, LocalTensor<float> gate, uint32_t h, float epsilon
)
{
    auto kp = (__ubuf__ BF*)key.GetPhyAddr();
    auto qp = (__ubuf__ BF*)query.GetPhyAddr();
    auto kgp = (__ubuf__ BF*)keyGamma.GetPhyAddr();
    auto qgp = (__ubuf__ BF*)queryGamma.GetPhyAddr();
    auto s = (__ubuf__ float*)stats.GetPhyAddr();
    auto g = (__ubuf__ float*)gate.GetPhyAddr();
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<BF> kb, qb;
        Reg::RegTensor<float> k, q, k2, q2, temp, inv;
        Reg::RegTensor<float> kCarry, qCarry, kPlain, qPlain;
        EngramRms::Start(k2, kCarry, kPlain, all);
        EngramRms::Start(q2, qCarry, qPlain, all);
        for (uint16_t c = 0; c < static_cast<uint16_t>(h / 64U); ++c) {
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kb, kp + c * 64);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qb, qp + c * 64);
            Reg::Cast<float, BF, Up>(k, kb, all);
            Reg::Cast<float, BF, Up>(q, qb, all);
            Reg::Mul(temp, k, k, all);
            EngramRms::Accumulate(k2, kCarry, kPlain, temp, all);
            Reg::Mul(temp, q, q, all);
            EngramRms::Accumulate(q2, qCarry, qPlain, temp, all);
        }
        uint32_t count = 8;
        auto eight = Reg::UpdateMask<float>(count);
        EngramRms::Finish(k2, kCarry, kPlain, inv, h, epsilon, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(s, inv, eight);
        EngramRms::Finish(q2, qCarry, qPlain, inv, h, epsilon, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(s + 8, inv, eight);
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<BF> kb, qb, kgb, qgb, tmpB;
        Reg::RegTensor<float> k, q, gk, gq, ik, iq, cross, score, one, zero, neg, root, den, sgn;
        Reg::MaskReg pm, nm;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(ik, s);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(iq, s + 8);
        Reg::Duplicate(cross, 0.f, all);
        for (uint16_t c = 0; c < static_cast<uint16_t>(h / 64U); ++c) {
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kb, kp + c * 64);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qb, qp + c * 64);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kgb, kgp + c * 64);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qgb, qgp + c * 64);
            Reg::Cast<float, BF, Up>(k, kb, all);
            Reg::Cast<float, BF, Up>(q, qb, all);
            Reg::Cast<float, BF, Up>(gk, kgb, all);
            Reg::Cast<float, BF, Up>(gq, qgb, all);
            Reg::Mul(k, k, ik, all);
            Reg::Mul(q, q, iq, all);
            Reg::Mul(k, k, gk, all);
            Reg::Mul(q, q, gq, all);
            Reg::Mul(q, q, k, all);
            Reg::Add(cross, cross, q, all);
        }
        Reg::ReduceSum(score, cross, all);
        Reg::Duplicate(score, score, all);
        Reg::Muls(score, score, Geometry::scoreScale, all);
        Reg::Duplicate(one, 1.f, all);
        Reg::Duplicate(zero, 0.f, all);
        Reg::Duplicate(neg, -1.f, all);
        Reg::Abs(root, score, all);
        Reg::Maxs(root, root, epsilon, all);
        Reg::Sqrt(root, root, all);
        Reg::CompareScalar<float, CMPMODE::GT>(pm, score, 0.f, all);
        Reg::CompareScalar<float, CMPMODE::LT>(nm, score, 0.f, all);
        Reg::Select(sgn, one, zero, pm);
        Reg::Select(sgn, neg, sgn, nm);
        Reg::Mul(root, root, sgn, all);
        Reg::Muls(root, root, -1.f, all);
        Reg::Exp(den, root, all);
        Reg::Adds(den, den, 1.f, all);
        Reg::Div(den, one, den, all);
        uint32_t count = 8;
        auto eight = Reg::UpdateMask<float>(count);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(g, den, eight);
    }
    PipeBarrier<PIPE_V>();
}
__aicore__ inline void TailRow(
    LocalTensor<BF> value, LocalTensor<BF> hidden, LocalTensor<float> gamma, LocalTensor<float> gate,
    LocalTensor<float> rstd, LocalTensor<BF> delta, uint32_t h, float epsilon
)
{
    auto v = (__ubuf__ BF*)value.GetPhyAddr();
    auto q = (__ubuf__ BF*)hidden.GetPhyAddr();
    auto pg = (__ubuf__ float*)gamma.GetPhyAddr();
    auto gg = (__ubuf__ float*)gate.GetPhyAddr();
    auto ms = (__ubuf__ float*)rstd.GetPhyAddr();
    auto d = (__ubuf__ BF*)delta.GetPhyAddr();
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<BF> vb, db;
        Reg::RegTensor<float> vf, weight, ss, sq;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight, gg);
        Reg::RegTensor<float> correction, plainSum;
        EngramRms::Start(ss, correction, plainSum, all);
        for (uint16_t c = 0; c < static_cast<uint16_t>(h / 64U); ++c) {
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(vb, v + c * 64);
            Reg::Cast<float, BF, Up>(vf, vb, all);
            Reg::Mul(vf, vf, weight, all);
            Reg::Cast<BF, float, Down>(db, vf, all);
            Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(d + c * 64, db, all);
            Reg::Cast<float, BF, Up>(vf, db, all);
            Reg::Mul(sq, vf, vf, all);
            EngramRms::Accumulate(ss, correction, plainSum, sq, all);
        }
        EngramRms::Finish(ss, correction, plainSum, sq, h, epsilon, all);
        uint32_t count = 8;
        auto eight = Reg::UpdateMask<float>(count);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(ms, sq, eight);
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<BF> db, qb, tmpB, out;
        Reg::RegTensor<float> df, qf, g, r;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(r, ms);
        for (uint16_t c = 0; c < static_cast<uint16_t>(h / 64U); ++c) {
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(db, d + c * 64);
            Reg::Cast<float, BF, Up>(df, db, all);
            Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(g, pg + c * 64);
            Reg::Mul(df, df, r, all);
            Reg::Mul(df, df, g, all);
            AS_BF16(df);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qb, q + c * 64);
            Reg::Cast<float, BF, Up>(qf, qb, all);
            Reg::Add(qf, qf, df, all);
            Reg::Cast<BF, float, Down>(out, qf, all);
            Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(q + c * 64, out, all);
        }
    }
    PipeBarrier<PIPE_V>();
}
#undef AS_BF16
} // namespace Bf16Panels
