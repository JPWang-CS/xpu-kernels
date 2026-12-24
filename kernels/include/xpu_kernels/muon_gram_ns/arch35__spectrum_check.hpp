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
#include <type_traits>
#include <xpu_kernels/muon_gram_ns/arch35__norm_scale.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__control_fold.hpp>

namespace SmallSpectrum {
using namespace AscendC;
using GramNorm::lanes;
using GramNorm::vec;

__simd_vf__ inline void ResidualSquares(__ubuf__ float* data, __ubuf__ half* gram, __ubuf__ float* partial,
                                        float factor, uint16_t rows)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> sum, value, scaled, square;
    Reg::LoadAlign(sum, partial);
    for (uint16_t i = 0; i < rows; ++i) {
        Reg::RegTensor<half> packed;
        Reg::LoadAlign(value, data + i * lanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, gram + i * lanes);
        Reg::Cast<float, half, GramNorm::widen>(scaled, packed, mask);
        Reg::Muls(scaled, scaled, factor, mask);
        Reg::Sub(value, value, scaled, mask);
        Reg::Mul(square, value, value, mask);
        Reg::Add(sum, sum, square, mask);
    }
    Reg::StoreAlign(partial, sum, mask);
}

template <class T>
__simd_vf__ inline void Squares(__ubuf__ T* data, __ubuf__ float* partial, uint16_t rows)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> sum, value, square;
    Reg::LoadAlign(sum, partial);
    for (uint16_t i = 0; i < rows; ++i) {
        if constexpr (std::is_same_v<T, float>) {
            Reg::LoadAlign(value, data + i * lanes);
        } else {
            Reg::RegTensor<half> packed;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, data + i * lanes);
            Reg::Cast<float, half, GramNorm::widen>(value, packed, mask);
        }
        Reg::Mul(square, value, value, mask);
        Reg::Add(sum, sum, square, mask);
    }
    Reg::StoreAlign(partial, sum, mask);
}

template <class T, bool restart = false>
__aicore__ inline void Reduce(GM_ADDR input, GM_ADDR ws, int m, int k, int blocks)
{
    constexpr int chunk = 8192;
    constexpr int slots = 2;
    const int block = GetBlockIdx();
    const uint64_t count = static_cast<uint64_t>(m) * m;
    const uint32_t span = blocks * lanes;
    GlobalTensor<T> src;
    GlobalTensor<float> scratch;
    GlobalTensor<half> gram;
    constexpr int gramOffset = chunk * slots * sizeof(float) + 2 * lanes * sizeof(float);
    float factor = 0.f;
    if constexpr (std::is_same_v<T, float>) {
        GM_ADDR plane = ws + 2ULL * NS::CONTROL_BYTES + 6ULL * m * k;
        gram.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(plane), count);
        factor = 4096.f * GramFold::Shift(m, k);
    }
    src.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input), count);
    scratch.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + NS::CONTROL_BYTES + 6ULL * m * k), 2 * span);
    LocalTensor<T> data(TPosition::VECIN, 0, chunk * slots);
    LocalTensor<float> sums(TPosition::VECOUT, chunk * slots * sizeof(T), 2 * lanes);
    Duplicate(sums, 0.f, 2 * lanes);
    PipeBarrier<PIPE_V>();
    for (int i = 0; i < slots; ++i)
        SetFlag<HardEvent::V_MTE2>(i);
    int slot = 0;
    for (uint64_t off = static_cast<uint64_t>(block) * chunk; off < count;
         off += static_cast<uint64_t>(blocks) * chunk) {
        WaitFlag<HardEvent::V_MTE2>(slot);
        DataCopy(data[slot * chunk], src[off], chunk);
        if constexpr (std::is_same_v<T, float>) {
            LocalTensor<half> panel(TPosition::VECIN, gramOffset, slots * chunk);
            DataCopy(panel[slot * chunk], gram[off], chunk);
        }
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        auto x = reinterpret_cast<__ubuf__ T*>(data.GetPhyAddr()) + slot * chunk;
        auto p = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
        if constexpr (std::is_same_v<T, float>) {
            LocalTensor<half> panel(TPosition::VECIN, gramOffset, slots * chunk);
            auto r = reinterpret_cast<__ubuf__ half*>(panel.GetPhyAddr()) + slot * chunk;
            ResidualSquares(x, r, p, factor, chunk / lanes);
            ResidualSquares(x + vec, r + vec, p + vec, factor, chunk / lanes);
        } else {
            Squares<T>(x, p, chunk / lanes);
            Squares<T>(x + vec, p + vec, chunk / lanes);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(slot);
        slot ^= 1;
    }
    for (int i = 0; i < slots; ++i)
        WaitFlag<HardEvent::V_MTE2>(i);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(scratch[block * lanes], sums, lanes);
    DataCopy(scratch[span + block * lanes], sums[lanes], lanes);
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    if (block == 0) {
        constexpr int stage = restart                  ? GramFold::restartStage :
                              std::is_same_v<T, float> ? GramFold::spectrumStage :
                                                         NS::Advance;
        GramFold::Read(ws, m, k, blocks, stage);
    }
}

__aicore__ inline int Selected(GM_ADDR ws)
{
    GlobalTensor<int32_t> control;
    control.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws), 16);
    DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(control);
    return control.GetValue(GramFold::spectrumFlag);
}
} // namespace SmallSpectrum
