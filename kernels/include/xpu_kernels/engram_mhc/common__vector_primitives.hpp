/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENGRAM_ONCHIP_VEC_PRIMITIVES_H_
#define ENGRAM_ONCHIP_VEC_PRIMITIVES_H_

// Gate calculation on the vector core.
//   nq = q * rstd_q * query_gamma; nk = k * rstd_k * key_gamma
//   score = sum(nq * nk) / sqrt(H)
//   gate = sigmoid(sign(score) * sqrt(clamp(|score|, 1e-6)))
//   delta = bf16(gate * value_fp32)
// No rstd factoring outside the dot, no gamma folding, no early BF16
// quantization of partials.

#include <kernel_operator.h>

namespace engram_onchip {

using namespace AscendC;

constexpr uint32_t kVecB32 = 64; // CANN 9.2 dav-c310 vector width, FP32 lanes

// Keep the two conversion contracts explicit at the Reg API boundary.  These
// are the same fields used by the SDK's 3510 examples: BF16->FP32 is an
// unpacking conversion with no numeric rounding, while FP32->BF16 must use
// CAST_RINT and no saturation.
constexpr Reg::CastTrait kCastB16ToB32 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN
};
constexpr Reg::CastTrait kCastB32ToB16 = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT
};

// Segment reductions keep only one 64-lane FP32 vector in UB.  `first`
// selects the initial partial; later segments add to the scalar broadcast in
// stats.  The loop order is deliberately the source order 0,64,...,H-64.
__aicore__ inline void AccumulateSquareSegmentReg(LocalTensor<float> x, LocalTensor<float> stats, bool first)
{
    __ubuf__ float* src = (__ubuf__ float*)x.GetPhyAddr();
    __ubuf__ float* dst = (__ubuf__ float*)stats.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> in;
        AscendC::Reg::RegTensor<float> sq;
        AscendC::Reg::RegTensor<float> part;
        AscendC::Reg::RegTensor<float> old;
        AscendC::Reg::RegTensor<float> total;
        AscendC::Reg::RegTensor<float> bc;
        AscendC::Reg::MaskReg all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(in, src);
        AscendC::Reg::Mul(sq, in, in, all);
        AscendC::Reg::ReduceSum(part, sq, all);
        if (first) {
            total = part;
        } else {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(old, dst);
            AscendC::Reg::Add(total, old, part, all);
        }
        AscendC::Reg::Duplicate(bc, total, all);
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(dst, bc, all);
    }
    PipeBarrier<PIPE_V>();
}

// BF16 source variant of the square reduction.  The source segment is loaded
// and widened inside the VF; no FP32 segment is materialized in UB.
__aicore__ inline void AccumulateSquareBf16SegmentReg(LocalTensor<bfloat16_t> x, LocalTensor<float> stats, bool first)
{
    __ubuf__ bfloat16_t* src = (__ubuf__ bfloat16_t*)x.GetPhyAddr();
    __ubuf__ float* dst = (__ubuf__ float*)stats.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::RegTensor<bfloat16_t> inB16;
        Reg::RegTensor<float> in;
        Reg::RegTensor<float> sq;
        Reg::RegTensor<float> part;
        Reg::RegTensor<float> old;
        Reg::RegTensor<float> total;
        Reg::RegTensor<float> bc;
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(inB16, src);
        Reg::Cast<float, bfloat16_t, kCastB16ToB32>(in, inB16, all);
        Reg::Mul(sq, in, in, all);
        Reg::ReduceSum(part, sq, all);
        if (first) {
            total = part;
        } else {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(old, dst);
            Reg::Add(total, old, part, all);
        }
        Reg::Duplicate(bc, total, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(dst, bc, all);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void
AccumulateDotSegmentReg(LocalTensor<float> lhs, LocalTensor<float> rhs, LocalTensor<float> stats, bool first)
{
    __ubuf__ float* a = (__ubuf__ float*)lhs.GetPhyAddr();
    __ubuf__ float* b = (__ubuf__ float*)rhs.GetPhyAddr();
    __ubuf__ float* dst = (__ubuf__ float*)stats.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> ar;
        AscendC::Reg::RegTensor<float> br;
        AscendC::Reg::RegTensor<float> prod;
        AscendC::Reg::RegTensor<float> part;
        AscendC::Reg::RegTensor<float> old;
        AscendC::Reg::RegTensor<float> total;
        AscendC::Reg::RegTensor<float> bc;
        AscendC::Reg::MaskReg all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(ar, a);
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(br, b);
        AscendC::Reg::Mul(prod, ar, br, all);
        AscendC::Reg::ReduceSum(part, prod, all);
        if (first) {
            total = part;
        } else {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(old, dst);
            AscendC::Reg::Add(total, old, part, all);
        }
        AscendC::Reg::Duplicate(bc, total, all);
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(dst, bc, all);
    }
    PipeBarrier<PIPE_V>();
}

// Direct BF16 Key/Query dot segment.  It preserves the existing order
// ((x * rstd) * gamma) for both operands, then performs the same FP32 dot
// reduction.  The BF16 loads and both widenings stay in the VF.
__aicore__ inline void AccumulateNormalizedDotBf16SegmentReg(
    LocalTensor<bfloat16_t> lhs, LocalTensor<bfloat16_t> rhs, LocalTensor<bfloat16_t> lhsGamma,
    LocalTensor<bfloat16_t> rhsGamma, LocalTensor<float> lhsStats, LocalTensor<float> rhsStats,
    LocalTensor<float> dotStats, bool first
)
{
    __ubuf__ bfloat16_t* lhsPtr = (__ubuf__ bfloat16_t*)lhs.GetPhyAddr();
    __ubuf__ bfloat16_t* rhsPtr = (__ubuf__ bfloat16_t*)rhs.GetPhyAddr();
    __ubuf__ bfloat16_t* lhsGammaPtr = (__ubuf__ bfloat16_t*)lhsGamma.GetPhyAddr();
    __ubuf__ bfloat16_t* rhsGammaPtr = (__ubuf__ bfloat16_t*)rhsGamma.GetPhyAddr();
    __ubuf__ float* lhsStatsPtr = (__ubuf__ float*)lhsStats.GetPhyAddr();
    __ubuf__ float* rhsStatsPtr = (__ubuf__ float*)rhsStats.GetPhyAddr();
    __ubuf__ float* dotStatsPtr = (__ubuf__ float*)dotStats.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::RegTensor<bfloat16_t> lhsB16;
        Reg::RegTensor<bfloat16_t> rhsB16;
        Reg::RegTensor<bfloat16_t> lhsGammaB16;
        Reg::RegTensor<bfloat16_t> rhsGammaB16;
        Reg::RegTensor<float> lhsF32;
        Reg::RegTensor<float> rhsF32;
        Reg::RegTensor<float> lhsGammaF32;
        Reg::RegTensor<float> rhsGammaF32;
        Reg::RegTensor<float> lhsRstd;
        Reg::RegTensor<float> rhsRstd;
        Reg::RegTensor<float> product;
        Reg::RegTensor<float> part;
        Reg::RegTensor<float> old;
        Reg::RegTensor<float> total;
        Reg::RegTensor<float> bc;
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(lhsB16, lhsPtr);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(rhsB16, rhsPtr);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(lhsGammaB16, lhsGammaPtr);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(rhsGammaB16, rhsGammaPtr);
        Reg::Cast<float, bfloat16_t, kCastB16ToB32>(lhsF32, lhsB16, all);
        Reg::Cast<float, bfloat16_t, kCastB16ToB32>(rhsF32, rhsB16, all);
        Reg::Cast<float, bfloat16_t, kCastB16ToB32>(lhsGammaF32, lhsGammaB16, all);
        Reg::Cast<float, bfloat16_t, kCastB16ToB32>(rhsGammaF32, rhsGammaB16, all);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(lhsRstd, lhsStatsPtr);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rhsRstd, rhsStatsPtr);
        Reg::Mul(lhsF32, lhsF32, lhsRstd, all);
        Reg::Mul(lhsF32, lhsF32, lhsGammaF32, all);
        Reg::Mul(rhsF32, rhsF32, rhsRstd, all);
        Reg::Mul(rhsF32, rhsF32, rhsGammaF32, all);
        Reg::Mul(product, lhsF32, rhsF32, all);
        Reg::ReduceSum(part, product, all);
        if (first) {
            total = part;
        } else {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(old, dotStatsPtr);
            Reg::Add(total, old, part, all);
        }
        Reg::Duplicate(bc, total, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(dotStatsPtr, bc, all);
    }
    PipeBarrier<PIPE_V>();
}

// Row-scope reductions over the full H in source order, 64 lanes at a time.
__aicore__ inline void ReduceSquareReg(LocalTensor<float> x, LocalTensor<float> stats, uint32_t n)
{
    const uint16_t loops = static_cast<uint16_t>(n / kVecB32);
    __ubuf__ float* src = (__ubuf__ float*)x.GetPhyAddr();
    __ubuf__ float* dst = (__ubuf__ float*)stats.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> in;
        AscendC::Reg::RegTensor<float> sq;
        AscendC::Reg::RegTensor<float> sum;
        AscendC::Reg::RegTensor<float> total;
        AscendC::Reg::RegTensor<float> bc;
        AscendC::Reg::MaskReg all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(in, src);
        AscendC::Reg::Mul(sq, in, in, all);
        AscendC::Reg::ReduceSum(total, sq, all);
        for (uint16_t i = 1; i < loops; ++i) {
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(in, src + i * kVecB32);
            AscendC::Reg::Mul(sq, in, in, all);
            AscendC::Reg::ReduceSum(sum, sq, all);
            AscendC::Reg::Add(total, total, sum, all);
        }
        // ReduceSum defines only lane 0 (GDN stage2 idiom): broadcast with a
        // reg-reg Duplicate and store the full vector.  The previous
        // DIST_FIRST_ELEMENT_B32 store to UB silently did nothing on device
        // (attempt-9: score/gate/delta all garbage downstream of stats[0]).
        AscendC::Reg::Duplicate(bc, total, all);
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(dst, bc, all);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void
ReduceDotReg(LocalTensor<float> lhs, LocalTensor<float> rhs, LocalTensor<float> stats, uint32_t n)
{
    const uint16_t loops = static_cast<uint16_t>(n / kVecB32);
    __ubuf__ float* a = (__ubuf__ float*)lhs.GetPhyAddr();
    __ubuf__ float* b = (__ubuf__ float*)rhs.GetPhyAddr();
    __ubuf__ float* dst = (__ubuf__ float*)stats.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> ar;
        AscendC::Reg::RegTensor<float> br;
        AscendC::Reg::RegTensor<float> prod;
        AscendC::Reg::RegTensor<float> sum;
        AscendC::Reg::RegTensor<float> total;
        AscendC::Reg::RegTensor<float> bc;
        AscendC::Reg::MaskReg all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(ar, a);
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(br, b);
        AscendC::Reg::Mul(prod, ar, br, all);
        AscendC::Reg::ReduceSum(total, prod, all);
        for (uint16_t i = 1; i < loops; ++i) {
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(ar, a + i * kVecB32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(br, b + i * kVecB32);
            AscendC::Reg::Mul(prod, ar, br, all);
            AscendC::Reg::ReduceSum(sum, prod, all);
            AscendC::Reg::Add(total, total, sum, all);
        }
        AscendC::Reg::Duplicate(bc, total, all);
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(dst, bc, all);
    }
    PipeBarrier<PIPE_V>();
}

// stats[0] = sum of squares -> stats[0..63] = rstd (1/sqrt(mean + eps)).
__aicore__ inline void ComputeRstdReg(LocalTensor<float> stats, float invCount, float eps)
{
    __ubuf__ float* p = (__ubuf__ float*)stats.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> sum;
        AscendC::Reg::RegTensor<float> root;
        AscendC::Reg::RegTensor<float> one;
        AscendC::Reg::RegTensor<float> rstd;
        AscendC::Reg::MaskReg all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum, p);
        AscendC::Reg::Muls(sum, sum, invCount, all);
        AscendC::Reg::Adds(sum, sum, eps, all);
        AscendC::Reg::Sqrt(root, sum, all);
        AscendC::Reg::Duplicate(one, 1.0f, all);
        AscendC::Reg::Div(rstd, one, root, all);
        // rstd is all-lane (BRC scalar source); full-vector store replaces
        // the silently-dropping single-element store to UB (attempt-9).
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(p, rstd, all);
    }
    PipeBarrier<PIPE_V>();
}

// In-place x = (x * rstd) * gamma; rstd broadcast from stats[0].
__aicore__ inline void
ScaleGammaReg(LocalTensor<float> x, LocalTensor<float> gamma, LocalTensor<float> stats, uint32_t n)
{
    __ubuf__ float* xp = (__ubuf__ float*)x.GetPhyAddr();
    __ubuf__ float* gp = (__ubuf__ float*)gamma.GetPhyAddr();
    __ubuf__ float* sp = (__ubuf__ float*)stats.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> xr;
        AscendC::Reg::RegTensor<float> gr;
        AscendC::Reg::RegTensor<float> rstd;
        AscendC::Reg::RegTensor<float> out;
        AscendC::Reg::MaskReg all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstd, sp);
        const uint16_t loops = static_cast<uint16_t>(n / kVecB32);
        for (uint16_t i = 0; i < loops; ++i) {
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(xr, xp + i * kVecB32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(gr, gp + i * kVecB32);
            AscendC::Reg::Mul(xr, xr, rstd, all);
            AscendC::Reg::Mul(out, xr, gr, all);
            AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(xp + i * kVecB32, out, all);
        }
    }
    PipeBarrier<PIPE_V>();
}

// score at stats[0] -> gate stored to gateSlot (8-float slot, gate in all
// lanes; score = score * invSqrtH; signed-sqrt; sigmoid).
__aicore__ inline void ComputeGateReg(LocalTensor<float> stats, float invSqrtH, LocalTensor<float> gateOut)
{
    __ubuf__ float* p = (__ubuf__ float*)stats.GetPhyAddr();
    __ubuf__ float* g = (__ubuf__ float*)gateOut.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> score;
        AscendC::Reg::RegTensor<float> absScore;
        AscendC::Reg::RegTensor<float> root;
        AscendC::Reg::RegTensor<float> sign;
        AscendC::Reg::RegTensor<float> pos;
        AscendC::Reg::RegTensor<float> neg;
        AscendC::Reg::RegTensor<float> zero;
        AscendC::Reg::RegTensor<float> one;
        AscendC::Reg::RegTensor<float> expDenom;
        AscendC::Reg::RegTensor<float> gate;
        AscendC::Reg::MaskReg all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg posMask;
        AscendC::Reg::MaskReg negMask;
        uint32_t slotLanes = 8U;
        AscendC::Reg::MaskReg slotMask = AscendC::Reg::UpdateMask<float>(slotLanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(score, p);
        AscendC::Reg::Muls(score, score, invSqrtH, all);
        AscendC::Reg::Abs(absScore, score, all);
        AscendC::Reg::Maxs(absScore, absScore, 1.0e-6f, all);
        AscendC::Reg::Sqrt(root, absScore, all);
        AscendC::Reg::Duplicate(zero, 0.0f, all);
        AscendC::Reg::Duplicate(one, 1.0f, all);
        AscendC::Reg::Duplicate(neg, -1.0f, all);
        AscendC::Reg::CompareScalar<float, CMPMODE::GT>(posMask, score, 0.0f, all);
        AscendC::Reg::CompareScalar<float, CMPMODE::LT>(negMask, score, 0.0f, all);
        AscendC::Reg::Select(sign, one, zero, posMask);
        AscendC::Reg::Select(sign, neg, sign, negMask);
        AscendC::Reg::Mul(root, root, sign, all);
        AscendC::Reg::Muls(root, root, -1.0f, all);
        AscendC::Reg::Exp(expDenom, root, all);
        AscendC::Reg::Adds(expDenom, expDenom, 1.0f, all);
        AscendC::Reg::Div(gate, one, expDenom, all);
        // gate is all-lane (BRC scalar source); the 8-float slot store
        // replaces the silently-dropping single-element store (attempt-9).
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(g, gate, slotMask);
    }
    PipeBarrier<PIPE_V>();
}

// In-place x = x * gate; gate broadcast from the single FP32 at gateSlot.
__aicore__ inline void ScaleByGateReg(LocalTensor<float> x, LocalTensor<float> gateSlot, uint32_t n)
{
    __ubuf__ float* xp = (__ubuf__ float*)x.GetPhyAddr();
    __ubuf__ float* gp = (__ubuf__ float*)gateSlot.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> xr;
        AscendC::Reg::RegTensor<float> gate;
        AscendC::Reg::MaskReg all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gate, gp);
        const uint16_t loops = static_cast<uint16_t>(n / kVecB32);
        for (uint16_t i = 0; i < loops; ++i) {
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(xr, xp + i * kVecB32);
            AscendC::Reg::Mul(xr, xr, gate, all);
            AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(xp + i * kVecB32, xr, all);
        }
    }
    PipeBarrier<PIPE_V>();
}

// Load one BF16 Value segment, widen it once, and use the same FP32 register
// value for all four gates.  Each product is rounded to BF16 directly into
// its head-specific UB output slot; no FP32 Value or product scratch buffer is
// involved.  gateBase addresses the four 8-float broadcast slots for one row.
__aicore__ inline void MulValueByFourGatesReg(
    LocalTensor<bfloat16_t> value, LocalTensor<float> gateMat, uint32_t gateBase, LocalTensor<bfloat16_t> output0,
    LocalTensor<bfloat16_t> output1, LocalTensor<bfloat16_t> output2, LocalTensor<bfloat16_t> output3, uint32_t n
)
{
    __ubuf__ bfloat16_t* valuePtr = (__ubuf__ bfloat16_t*)value.GetPhyAddr();
    __ubuf__ float* gatePtr = (__ubuf__ float*)gateMat.GetPhyAddr() + gateBase;
    __ubuf__ bfloat16_t* output0Ptr = (__ubuf__ bfloat16_t*)output0.GetPhyAddr();
    __ubuf__ bfloat16_t* output1Ptr = (__ubuf__ bfloat16_t*)output1.GetPhyAddr();
    __ubuf__ bfloat16_t* output2Ptr = (__ubuf__ bfloat16_t*)output2.GetPhyAddr();
    __ubuf__ bfloat16_t* output3Ptr = (__ubuf__ bfloat16_t*)output3.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::RegTensor<bfloat16_t> valueB16;
        Reg::RegTensor<float> valueF32;
        Reg::RegTensor<float> gate0;
        Reg::RegTensor<float> gate1;
        Reg::RegTensor<float> gate2;
        Reg::RegTensor<float> gate3;
        Reg::RegTensor<float> productF32;
        Reg::RegTensor<bfloat16_t> productB16;
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(gate0, gatePtr);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(gate1, gatePtr + 8U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(gate2, gatePtr + 16U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(gate3, gatePtr + 24U);
        const uint16_t loops = static_cast<uint16_t>(n / kVecB32);
        for (uint16_t i = 0; i < loops; ++i) {
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(valueB16, valuePtr + i * kVecB32);
            Reg::Cast<float, bfloat16_t, kCastB16ToB32>(valueF32, valueB16, all);

            Reg::Mul(productF32, valueF32, gate0, all);
            Reg::Cast<bfloat16_t, float, kCastB32ToB16>(productB16, productF32, all);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(output0Ptr + i * kVecB32, productB16, all);

            Reg::Mul(productF32, valueF32, gate1, all);
            Reg::Cast<bfloat16_t, float, kCastB32ToB16>(productB16, productF32, all);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(output1Ptr + i * kVecB32, productB16, all);

            Reg::Mul(productF32, valueF32, gate2, all);
            Reg::Cast<bfloat16_t, float, kCastB32ToB16>(productB16, productF32, all);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(output2Ptr + i * kVecB32, productB16, all);

            Reg::Mul(productF32, valueF32, gate3, all);
            Reg::Cast<bfloat16_t, float, kCastB32ToB16>(productB16, productF32, all);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(output3Ptr + i * kVecB32, productB16, all);
        }
    }
    PipeBarrier<PIPE_V>();
}

} // namespace engram_onchip

#endif // ENGRAM_ONCHIP_VEC_PRIMITIVES_H_
