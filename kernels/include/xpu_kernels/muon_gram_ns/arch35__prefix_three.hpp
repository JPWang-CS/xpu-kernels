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
#include <xpu_kernels/muon_gram_ns/arch35__spectrum_check.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__gram_epilogue.hpp>

namespace PrefixThree {
constexpr float scale = 4096.f;
constexpr float basis = 256.f;
constexpr float unit = scale * 0.0018f;
enum class Step { Seed, Fourth, Output };

template <Step step, class Chain>
__aicore__ inline void Dual(Chain& ns)
{
    using namespace GramEpilogue;
    constexpr int slots = 2;
    constexpr int inputs = step == Step::Seed ? 1 : step == Step::Fourth ? 2 : 4;
    constexpr int width = step == Step::Output ? pairWidth : 8192;
    constexpr int bank = slots * width * sizeof(half);
    constexpr int first = step == Step::Fourth ? 1 : 0;
    constexpr int outA = step == Step::Seed ? 1 : step == Step::Fourth ? 3 : 5;
    constexpr int outB = step == Step::Seed ? 2 : step == Step::Fourth ? 4 : 0;
    const uint64_t size = static_cast<uint64_t>(ns.m) * ns.m;
    GlobalTensor<float> source;
    GlobalTensor<half> x0, x1, x2, x3, dstA, dstB;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ns.Acc()), size);
    x0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ns.Plane(first)), size);
    if constexpr (inputs >= 2)
        x1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ns.Plane(first + 1)), size);
    if constexpr (inputs == 4) {
        x2.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ns.Plane(2)), size);
        x3.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ns.Plane(3)), size);
    }
    dstA.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ns.Plane(outA)), size);
    dstB.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ns.Plane(outB)), size);
    LocalTensor<float> acc(TPosition::VECIN, 0, slots * width);
    LocalTensor<half> data(TPosition::VECIN, 2 * bank, slots * inputs * width);
    LocalTensor<half> a(TPosition::VECOUT, (2 + inputs) * bank, slots * width);
    LocalTensor<half> b(TPosition::VECOUT, (3 + inputs) * bank, slots * width);
    for (int i = 0; i < slots; ++i)
        SetFlag<HardEvent::MTE3_MTE2>(i);
    const uint64_t stride = static_cast<uint64_t>(ns.cores) * 2 * width;
    int slot = 0;
    for (uint64_t off = static_cast<uint64_t>(GetBlockIdx()) * width; off < size; off += stride) {
        const int local = slot * width;
        const int base = local * inputs;
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(acc[local], source[off], width);
        DataCopy(data[base], x0[off], width);
        if constexpr (inputs >= 2)
            DataCopy(data[base + width], x1[off], width);
        if constexpr (inputs == 4) {
            DataCopy(data[base + 2 * width], x2[off], width);
            DataCopy(data[base + 3 * width], x3[off], width);
        }
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        auto sum = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()) + local;
        auto x = reinterpret_cast<__ubuf__ half*>(data.GetPhyAddr()) + base;
        auto y = reinterpret_cast<__ubuf__ half*>(a.GetPhyAddr()) + local;
        auto z = reinterpret_cast<__ubuf__ half*>(b.GetPhyAddr()) + local;
        if constexpr (step == Step::Seed) {
            Apply<LINEAR, half>(sum, x, x, y, width / vec, 0, ns.m + 1, basis / (unit * unit), 0.f, 0.f);
            Apply<LINEAR, half>(sum, x, x, z, width / vec, 0, ns.m + 1, -0.5f * basis / (unit * unit), basis / unit,
                                0.f);
        } else if constexpr (step == Step::Fourth) {
            Apply<LINEAR, half>(sum, x, x + width, y, width / vec, 0, ns.m + 1, 1.f / basis, 0.f, 0.f);
            Apply<LINEAR, half>(sum, x, x + width, z, width / vec, 0, ns.m + 1, -0.07f / basis, 0.72f, 0.28f);
        } else {
            const int pitch = ns.m + 1;
            const int diag = (pitch - off % pitch) % pitch;
            PairTile(sum, x, y, width / vec, diag, pitch, 8.17108156762913e-07f, -6.15349856549513f,
                     0.04745304119410936f, 0.009956017509543226f, -0.001581897957141594f, 0.f, 60.38143558032f);
            PairTile(sum, x, z, width / vec, diag, pitch, -2.1246280389754478e-05f * scale, 0.8901107399109801f * scale,
                     -0.011617334075698774f * scale, -0.026899792504417812f * scale, 0.0008134883518991481f * scale,
                     0.f, 0.f);
        }
        // Plane 0 is overwritten only after both VFs have consumed this AIV's own stripe.
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(dstA[off], a[local], width);
        DataCopy(dstB[off], b[local], width);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
        slot ^= 1;
    }
    for (int i = 0; i < slots; ++i)
        WaitFlag<HardEvent::MTE3_MTE2>(i);
    PipeBarrier<PIPE_ALL>();
}

template <class Chain>
__aicore__ inline bool Run(Chain& ns)
{
    if ASCEND_IS_AIV {
        Dual<Step::Seed>(ns);
    }
    ns.FinishVector();
    ns.Self(2);
    ns.Linear(2, 1.f / basis, 0, 0.f);
    ns.Self(1);
    if ASCEND_IS_AIV {
        Dual<Step::Fourth>(ns);
    }
    ns.FinishVector();
    ns.Self(4);
    if ASCEND_IS_AIV {
        Dual<Step::Output>(ns);
    }
    ns.FinishVector();
    if ASCEND_IS_AIV {
        SmallSpectrum::Reduce<half>(ns.Plane(0), ns.ws, ns.m, ns.k, ns.cores * 2);
    }
    ns.FinishVector();
    return ns.Accepted();
}
} // namespace PrefixThree
