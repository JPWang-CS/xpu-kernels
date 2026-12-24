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
#include <kernel_operator.h>
#include <cfloat>

// Like PanguMegaMhc, represent a nonnegative statistic by sum minus carry.
namespace EngramRms {
using namespace AscendC;
using F32 = Reg::RegTensor<float>;

__simd_callee__ inline Reg::MaskReg MaskForCount(uint32_t count)
{
    return Reg::UpdateMask<float>(count);
}

__simd_callee__ inline void Start(F32& sum, F32& carry, F32& ordinary, Reg::MaskReg& mask)
{
    Reg::Duplicate(sum, 0.f, mask);
    Reg::Duplicate(carry, 0.f, mask);
    Reg::Duplicate(ordinary, 0.f, mask);
}

// The independent sum preserves NaN and overflow when Kahan encounters Inf - Inf.
__simd_callee__ inline void Accumulate(F32& sum, F32& carry, F32& ordinary, F32& square, Reg::MaskReg& mask)
{
    F32 adjusted, next, diff;
    Reg::Add(ordinary, ordinary, square, mask);
    Reg::Sub(adjusted, square, carry, mask);
    Reg::Add(next, sum, adjusted, mask);
    Reg::Sub(diff, next, sum, mask);
    Reg::Sub(carry, diff, adjusted, mask);
    Reg::Adds(sum, next, 0.f, mask);
}

__simd_callee__ inline void AddCompensatedRegisters(Reg::RegTensor<float>& left, Reg::RegTensor<float>& leftCarry,
                                                    Reg::RegTensor<float>& right, Reg::RegTensor<float>& rightCarry,
                                                    Reg::MaskReg& mask)
{
    Reg::RegTensor<float> next;
    Reg::RegTensor<float> virtualRight;
    Reg::RegTensor<float> virtualLeft;
    Reg::RegTensor<float> leftError;
    Reg::RegTensor<float> rightError;
    Reg::RegTensor<float> limit;
    Reg::RegTensor<float> zero;
    Reg::MaskReg finite;
    Reg::Duplicate(limit, FLT_MAX, mask);
    Reg::Duplicate(zero, 0.0f, mask);
    Reg::Add(next, left, right, mask);
    Reg::Sub(virtualRight, next, left, mask);
    Reg::Sub(virtualLeft, next, virtualRight, mask);
    Reg::Sub(leftError, left, virtualLeft, mask);
    Reg::Sub(rightError, right, virtualRight, mask);
    Reg::Add(leftError, leftError, rightError, mask);
    Reg::Add(leftCarry, leftCarry, rightCarry, mask);
    Reg::Sub(leftCarry, leftCarry, leftError, mask);
    // An overflowing positive sum retains +Inf without an Inf-Inf compensation.
    Reg::Compare<float, CMPMODE::LE>(finite, next, limit, mask);
    Reg::Select(leftCarry, leftCarry, zero, finite);
    Reg::Adds(left, next, 0.0f, mask);
}

// Split each nonnegative lane on a common binary grid. A bias >= 128 * peak
// leaves at most 17 significant integer bits per lane, so 64 high parts sum
// exactly in FP32. Reduce the signed residual separately and retain its sign
// convention (sum - carry) through the cross-panel TwoSum and Newton steps.
__simd_callee__ inline void Reduce(F32& sum, F32& carry, F32& ordinary, Reg::MaskReg& full)
{
    F32 peak, bias, upper, lower, highTotal, lowTotal, fallback, zero, limit;
    Reg::MaskReg finite;
    Reg::ReduceMax(peak, sum, full);
    Reg::Duplicate(bias, peak, full);
    Reg::Muls(bias, bias, 128.f, full);
    Reg::Mins(bias, bias, FLT_MAX * 0.25f, full);
    Reg::Add(upper, sum, bias, full);
    Reg::Sub(upper, upper, bias, full);
    Reg::Sub(lower, upper, sum, full);
    Reg::Add(lower, lower, carry, full);
    Reg::ReduceSum(highTotal, upper, full);
    Reg::ReduceSum(lowTotal, lower, full);
    Reg::ReduceSum(fallback, ordinary, full);
    auto lane = MaskForCount(1U);
    Reg::Duplicate(limit, FLT_MAX, lane);
    Reg::Duplicate(zero, 0.f, lane);
    Reg::Compare<float, CMPMODE::LE>(finite, highTotal, limit, lane);
    Reg::Select(sum, highTotal, fallback, finite);
    Reg::Select(carry, lowTotal, zero, finite);
}

// Carry the division and epsilon residuals into one Newton refinement of rsqrt.
__simd_callee__ inline void InverseLanes(F32& sum, F32& carry, F32& rms, float rowLength, float epsilon,
                                        Reg::MaskReg& mask)
{
    F32 scale, eps, one, mean, negative, product, error, halfInverse, meanCarry, initialInverse, limit;
    Reg::MaskReg finite;
    Reg::Duplicate(eps, epsilon, mask);
    Reg::Duplicate(one, 1.0f, mask);
    {
        Reg::RegTensor<float> zeroCarry;
        // Keep the low part of (sum-carry)/length+epsilon through the inverse-square-root refinement.
        Reg::Duplicate(scale, rowLength, mask);
        Reg::Div(rms, sum, scale, mask);
        Reg::Muls(negative, scale, -1.0f, mask);
        Reg::Adds(meanCarry, sum, 0.0f, mask);
        Reg::MulAddDst(meanCarry, rms, negative, mask);
        Reg::Sub(meanCarry, meanCarry, carry, mask);
        Reg::Div(meanCarry, meanCarry, scale, mask);
        Reg::Muls(meanCarry, meanCarry, -1.0f, mask);
        Reg::Duplicate(zeroCarry, 0.0f, mask);
        AddCompensatedRegisters(rms, meanCarry, eps, zeroCarry, mask);
    }
    Reg::Adds(mean, rms, 0.0f, mask);
    Reg::Sqrt(rms, mean, mask);
    Reg::Div(rms, one, rms, mask);
    Reg::Adds(initialInverse, rms, 0.0f, mask);
    Reg::Muls(negative, rms, -1.0f, mask);
    Reg::Mul(product, rms, mean, mask);
    Reg::Duplicate(error, 1.0f, mask);
    Reg::MulAddDst(error, product, negative, mask);
    {
        // Recover the low product in mean*rms before evaluating 1-mean*rms*rms.
        Reg::RegTensor<float> productError;
        Reg::Muls(productError, product, -1.0f, mask);
        Reg::MulAddDst(productError, rms, mean, mask);
        Reg::MulAddDst(error, productError, negative, mask);
        Reg::Mul(productError, meanCarry, rms, mask);
        Reg::MulAddDst(error, productError, rms, mask);
    }
    Reg::Muls(halfInverse, rms, 0.5f, mask);
    Reg::MulAddDst(rms, error, halfInverse, mask);
    // Preserve rsqrt(+Inf)=0 and NaN propagation instead of applying an invalid Newton correction.
    Reg::Duplicate(limit, FLT_MAX, mask);
    Reg::Compare<float, CMPMODE::LE>(finite, mean, limit, mask);
    Reg::Select(rms, rms, initialInverse, finite);
}

__simd_callee__ inline void Inverse(F32& sum, F32& carry, F32& rms, float rowLength, float epsilon,
                                   Reg::MaskReg& all)
{
    auto lane = MaskForCount(1U);
    InverseLanes(sum, carry, rms, rowLength, epsilon, lane);
    Reg::Duplicate(rms, rms, all);
}

__simd_callee__ inline void Finish(F32& sum, F32& carry, F32& ordinary, F32& inverse,
                                  float length, float epsilon, Reg::MaskReg& mask)
{
    Reduce(sum, carry, ordinary, mask);
    Inverse(sum, carry, inverse, length, epsilon, mask);
}

// Each statistic already occupies eight FP32 slots. Keep its low part next to the sum.
__simd_callee__ inline void StorePanel(__ubuf__ float* dst, F32& sum, F32& carry, F32& ordinary,
                                      bool first, Reg::MaskReg& mask)
{
    Reduce(sum, carry, ordinary, mask);
    if (!first) {
        F32 old, oldCarry;
        auto lane = MaskForCount(1U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(old, dst);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(oldCarry, dst + 1);
        AddCompensatedRegisters(sum, carry, old, oldCarry, lane);
    }
    Reg::Store<float>(dst, sum, 1U);
    Reg::Store<float>(dst + 1, carry, 1U);
}

__simd_callee__ inline void MergePanel(__ubuf__ float* dst, __ubuf__ float* src, Reg::MaskReg& lane)
{
    F32 left, leftCarry, right, rightCarry;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(left, dst);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(leftCarry, dst + 1);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(right, src);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rightCarry, src + 1);
    AddCompensatedRegisters(left, leftCarry, right, rightCarry, lane);
    Reg::Store<float>(dst, left, 1U);
    Reg::Store<float>(dst + 1, leftCarry, 1U);
}
} // namespace EngramRms
