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
#include <xpu_kernels/muon_gram_ns/arch35__muon_common.hpp>

namespace GramFold {
using namespace AscendC;

constexpr int spectrumStage = -1;
constexpr int restartStage = -2;
constexpr int spectrumFlag = 8;
constexpr int pairRoute = 1;
constexpr int tripleRoute = 2;
constexpr int broadRoute = 3;
constexpr int quadRoute = 4;
constexpr int sixRoute = 5;

__aicore__ inline float Shift(int m, int k)
{
    const float r = static_cast<float>(m) / static_cast<float>(k);
    return (1.f + 3.f * r + r * r) / ((1.f + r) * static_cast<float>(m));
}

__aicore__ inline bool Below(float total, float shift, float radius)
{
    // For L > a the spectral bound is at most L when ||R^2 - a*R||_F <= L*(L - a).
    constexpr float margin = 0.99f;
    const float limit = margin * radius;
    const float normLimit = 16777216.f * limit * (limit - shift);
    return limit > shift && total >= 0.f && total <= normLimit * normLimit;
}

__simd_vf__ inline void Sum(__ubuf__ float* x, __ubuf__ float* out, uint16_t groups)
{
    uint32_t active = 64;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> value, peak, next;
    Reg::Duplicate(value, 0.f, mask);
    Reg::Duplicate(peak, 0.f, mask);
    for (uint16_t i = 0; i < groups; ++i) {
        Reg::LoadAlign(next, x + i * 128);
        Reg::Add(value, value, next, mask);
        Reg::LoadAlign(next, x + (groups + i) * 128);
        Reg::Max(peak, peak, next, mask);
    }
    Reg::StoreAlign(out, value, mask);
    Reg::StoreAlign(out + 128, peak, mask);
}

__aicore__ inline void Read(GM_ADDR ws, int m, int k, int blocks, int stage, bool earlyRestart = false)
{
    constexpr int size = 128;
    constexpr int headerWords = 80;
    GlobalTensor<float> partial, destination;
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + NS::CONTROL_BYTES + 6ULL * m * k), 2 * size * blocks);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws), headerWords);
    LocalTensor<float> buf(TPosition::VECIN, 0, 2 * size * blocks);
    LocalTensor<float> out(TPosition::VECOUT, 65536, 2 * size);
    LocalTensor<float> cfg(TPosition::VECOUT, 67584, headerWords);
    LocalTensor<float> temp(TPosition::VECCALC, 68608, 64);
    DataCopy(cfg, destination, headerWords);
    DataCopy(buf, partial, 2 * size * blocks);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    auto from = reinterpret_cast<__ubuf__ float*>(buf.GetPhyAddr());
    auto to = reinterpret_cast<__ubuf__ float*>(out.GetPhyAddr());
    Sum(from, to, blocks);
    Sum(from + 64, to + 64, blocks);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    float total = 0.f;
    float mx = 0.f;
    for (int i = 0; i < size; ++i) {
        total += out.GetValue(i);
        float v = out.GetValue(i + size);
        if (v > mx)
            mx = v;
    }
    LocalTensor<int32_t> flags = cfg.ReinterpretCast<int32_t>();
    if (stage == NS::Norm) {
        Duplicate(temp, total, 64);
        PipeBarrier<PIPE_V>();
        Sqrt(temp, temp, 64);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        float root = temp.GetValue(0);
        union Bits {
            float f;
            uint32_t i;
        };
        Bits value{root};
        value.i = (value.i + 0x7fffU + ((value.i >> 16) & 1U)) & 0xffff0000U;
        value.f += 1.e-7f;
        value.i = (value.i + 0x7fffU + ((value.i >> 16) & 1U)) & 0xffff0000U;
        cfg.SetValue(5, value.f);
        Bits totalBits{total};
        Bits mxBits{mx};
        const uint32_t infBits = 0x7f800000U;
        const bool finiteOverflow = totalBits.i == infBits && mxBits.i > 0U && mxBits.i < infBits;
        if (finiteOverflow) {
            const uint32_t exp = (mxBits.i >> 23) & 0xffU;
            Bits prescaleBits{};
            prescaleBits.i = (255U - exp) << 23;
            cfg.SetValue(16, prescaleBits.f);
            flags.SetValue(17, 1);
        } else {
            cfg.SetValue(16, 1.0f);
            flags.SetValue(17, 0);
        }
        value.f = mx > 0.f ? 32768.f / mx : 1.f;
        value.i &= 0x7f800000U;
        cfg.SetValue(1, root + 1.e-7f);
        cfg.SetValue(2, value.f);
        cfg.SetValue(6, 64.f / (root + 1.e-7f));
        cfg.SetValue(3, (64.f / (root + 1.e-7f)) / value.f);
        flags.SetValue(4, total > 0.f && total < 3.4028234e38f && value.f > 0.f && value.f < 3.4028234e38f);
        cfg.SetValue(64, total);
        cfg.SetValue(65, mx);
    } else if (stage == NS::NormPrescaled) {
        Duplicate(temp, total, 64);
        PipeBarrier<PIPE_V>();
        Sqrt(temp, temp, 64);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        float root = temp.GetValue(0);
        const float prescale = cfg.GetValue(16);
        union Bits {
            float f;
            uint32_t i;
        };
        Bits value{root};
        value.i = (value.i + 0x7fffU + ((value.i >> 16) & 1U)) & 0xffff0000U;
        value.f += 1.e-7f * prescale;
        value.i = (value.i + 0x7fffU + ((value.i >> 16) & 1U)) & 0xffff0000U;
        cfg.SetValue(5, value.f);
    } else if (stage == NS::Convert) {
        flags.SetValue(spectrumFlag, 0);
        // Keep products of convertible inputs in the normal FP32 range.
        const float maxInput = cfg.GetValue(65);
        const bool safe = maxInput >= 1.f / 65536.f && maxInput <= 65536.f;
        flags.SetValue(4, flags.GetValue(4) && total == 0.f && safe);
        // A large crest factor identifies concentrated inputs sensitive to BF16 rounding.
        constexpr float maxCrestSquared = 64.f;
        const float elements = static_cast<float>(m) * static_cast<float>(k);
        if (flags.GetValue(4) && maxInput * maxInput * elements > maxCrestSquared * cfg.GetValue(64)) {
            flags.SetValue(4, 0);
        }
    } else if (stage == restartStage) {
        const float shift = Shift(m, k);
        const int route = Below(total, shift, 0.0024f) ? quadRoute :
                          Below(total, shift, 0.003f)  ? tripleRoute :
                          Below(total, shift, 0.005f)  ? broadRoute :
                                                         0;
        flags.SetValue(spectrumFlag, Below(total, shift, 0.0021f) ? sixRoute : route);
    } else if (stage == spectrumStage) {
        const float shift = Shift(m, k);
        const bool small = Below(total, shift, 0.003f);
        const int route = Below(total, shift, 0.002f) ? tripleRoute : pairRoute;
        flags.SetValue(spectrumFlag, Below(total, shift, 0.0021f) ? sixRoute : (small ? route : 0));
    } else {
        const float limit = stage == NS::GramZ ? 16777216.f / 64.f : 67108864.f * m;
        bool ok = total > 0.f && total <= limit;
        if (earlyRestart && stage == NS::GramZ && ok) {
            // For PSD R with trace <= 1, ||R^2-sR||F >= ||R||F (||R||F^2-s).
            // Use a margin for the pre-cast proxy. This test can only decline the fast path.
            constexpr float inverseScaleSquared = 1.f / 16777216.f;
            constexpr float broadRadius = 0.005f;
            constexpr float rejectionMargin = 2.f;
            const float energy = total * inverseScaleSquared;
            const float shift = Shift(m, k);
            const float excess = energy - shift;
            const float bound = rejectionMargin * broadRadius * (broadRadius - shift);
            if (excess > 0.f && energy * excess * excess > bound * bound) {
                ok = false;
                flags.SetValue(spectrumFlag, 0);
            }
        }
        flags.SetValue(4, ok);
    }
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    // Prescaling only updates the denominator. Other cores may still read the prescale flag.
    constexpr int denominatorBlockWords = 8;
    DataCopy(destination, cfg, stage == NS::NormPrescaled ? denominatorBlockWords : headerWords);
    PipeBarrier<PIPE_ALL>();
}
} // namespace GramFold
