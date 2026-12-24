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
#include <xpu_kernels/muon_gram_ns/arch35__muon_common.hpp>

namespace GramNorm {
using namespace AscendC;
using BF = bfloat16_t;
constexpr uint32_t lanes = NS::LANES;
constexpr uint32_t vec = 64;
constexpr uint32_t width = 32768;
constexpr uint32_t rows = width / lanes;
constexpr uint32_t slots = 2;
constexpr uint32_t normIndex = 5;
constexpr uint32_t prescaleIndex = 16;
constexpr uint32_t prescaleFlagIndex = 17;
constexpr Reg::CastTrait widen = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::UNKNOWN};
constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                   RoundMode::CAST_RINT};

// One SIMD register covers half of the original 128 independent lane sums.
__simd_vf__ inline void Accumulate(__ubuf__ BF* data, __ubuf__ float* state, uint16_t rowCount)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> sum, peak, value, square, magnitude;
    Reg::RegTensor<BF> packed;
    Reg::LoadAlign(sum, state);
    Reg::LoadAlign(peak, state + lanes);
    for (uint16_t r = 0; r < rowCount; ++r) {
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(packed, data + r * lanes);
        Reg::Cast<float, BF, widen>(value, packed, mask);
        Reg::Mul(square, value, value, mask);
        Reg::Add(sum, sum, square, mask);
        Reg::Abs(magnitude, value, mask);
        Reg::Max(peak, peak, magnitude, mask);
    }
    Reg::StoreAlign<float>(state, sum, mask);
    Reg::StoreAlign<float>(state + lanes, peak, mask);
}

__simd_vf__ inline void AccumulatePrescaled(__ubuf__ BF* data, __ubuf__ float* state, __ubuf__ float* info,
                                            uint16_t rowCount)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> sum, scale, value, square;
    Reg::RegTensor<BF> packed;
    Reg::LoadAlign(sum, state);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, info);
    for (uint16_t r = 0; r < rowCount; ++r) {
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(packed, data + r * lanes);
        Reg::Cast<float, BF, widen>(value, packed, mask);
        Reg::Mul(value, value, scale, mask);
        Reg::Mul(square, value, value, mask);
        Reg::Add(sum, sum, square, mask);
    }
    Reg::StoreAlign<float>(state, sum, mask);
}

__simd_vf__ inline void Divide(__ubuf__ BF* data, __ubuf__ float* info, uint16_t repeats)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> denom, value;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(denom, info + normIndex);
    for (uint16_t r = 0; r < repeats; ++r) {
        Reg::RegTensor<BF> packed;
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(packed, data + r * vec);
        Reg::Cast<float, BF, widen>(value, packed, mask);
        Reg::Div(value, value, denom, mask);
        Reg::Cast<BF, float, narrow>(packed, value, mask);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(data + r * vec, packed, mask);
    }
}

__simd_vf__ inline void DividePrescaled(__ubuf__ BF* data, __ubuf__ float* info, uint16_t repeats)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> denom, scale, value;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(denom, info + normIndex);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, info + prescaleIndex);
    for (uint16_t r = 0; r < repeats; ++r) {
        Reg::RegTensor<BF> packed;
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(packed, data + r * vec);
        Reg::Cast<float, BF, widen>(value, packed, mask);
        Reg::Mul(value, value, scale, mask);
        Reg::Div(value, value, denom, mask);
        Reg::Cast<BF, float, narrow>(packed, value, mask);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(data + r * vec, packed, mask);
    }
}
} // namespace GramNorm

__aicore__ inline void StrictNorm(GM_ADDR src, GM_ADDR ws, int m, int k, int block, int blocks, bool prescaled = false)
{
    using namespace AscendC;
    using namespace GramNorm;
    const uint64_t size = static_cast<uint64_t>(m) * k;
    const uint32_t stride = blocks * lanes;
    const uint32_t first = block * lanes;
    const uint32_t count = size <= first ? 0 : (size - first + stride - 1) / stride;
    GlobalTensor<BF> input;
    GlobalTensor<float> partial;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(src), size);
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + NS::CONTROL_BYTES + 6 * size), 2 * stride);
    LocalTensor<BF> buf(TPosition::VECIN, 0, slots * width);
    LocalTensor<float> state(TPosition::VECOUT, slots * width * sizeof(BF), 2 * lanes);
    LocalTensor<float> header(TPosition::VECIN, slots * width * sizeof(BF) + 2 * lanes * sizeof(float), 8);
    if (prescaled) {
        GlobalTensor<float> info;
        info.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws) + prescaleIndex, 8);
        DataCopy(header, info, 8);
        SetFlag<HardEvent::MTE2_V>(2);
        WaitFlag<HardEvent::MTE2_V>(2);
    }
    Duplicate(state, 0.f, 2 * lanes);
    PipeBarrier<PIPE_V>();
    for (int i = 0; i < slots; ++i) {
        SetFlag<HardEvent::V_MTE2>(i);
    }
    int slot = 0;
    for (uint32_t start = 0; start < count; start += rows) {
        const uint16_t height = count - start < rows ? count - start : rows;
        const uint32_t local = slot * width;
        DataCopyParams p{};
        p.blockCount = height;
        p.blockLen = lanes * sizeof(BF) / 32;
        p.srcStride = (stride - lanes) * sizeof(BF) / 32;
        WaitFlag<HardEvent::V_MTE2>(slot);
        DataCopy(buf[local], input[first + static_cast<uint64_t>(start) * stride], p);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        auto data = reinterpret_cast<__ubuf__ BF*>(buf.GetPhyAddr()) + local;
        auto sums = reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr());
        if (prescaled) {
            auto scaleInfo = reinterpret_cast<__ubuf__ float*>(header.GetPhyAddr());
            AccumulatePrescaled(data, sums, scaleInfo, height);
            AccumulatePrescaled(data + vec, sums + vec, scaleInfo, height);
        } else {
            Accumulate(data, sums, height);
            Accumulate(data + vec, sums + vec, height);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(slot);
        slot ^= 1;
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(partial[first], state, lanes);
    DataCopy(partial[first + stride], state[lanes], lanes);
    for (int i = 0; i < slots; ++i) {
        WaitFlag<HardEvent::V_MTE2>(i);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StrictScale(GM_ADDR src, GM_ADDR ws, int m, int k, int block, int blocks)
{
    using namespace AscendC;
    using namespace GramNorm;
    const uint64_t size = static_cast<uint64_t>(m) * k;
    constexpr int headerWords = 24;
    GlobalTensor<BF> input, output;
    GlobalTensor<float> info;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(src), size);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(ws + NS::CONTROL_BYTES + 4 * size), size);
    info.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws), headerWords);
    LocalTensor<BF> buf(TPosition::VECIN, 0, slots * width);
    LocalTensor<float> header(TPosition::VECIN, slots * width * sizeof(BF), headerWords);
    DataCopy(header, info, headerWords);
    SetFlag<HardEvent::MTE2_S>(2);
    WaitFlag<HardEvent::MTE2_S>(2);
    const bool usePrescale = header.GetValue(prescaleIndex) != 1.0f;
    for (int i = 0; i < slots; ++i) {
        SetFlag<HardEvent::MTE3_MTE2>(i);
    }
    const uint64_t stride = static_cast<uint64_t>(blocks) * width;
    int slot = 0;
    for (uint64_t off = static_cast<uint64_t>(block) * width; off < size; off += stride) {
        const uint32_t count = size - off < width ? size - off : width;
        const uint32_t local = slot * width;
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(buf[local], input[off], count);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        auto data = reinterpret_cast<__ubuf__ BF*>(buf.GetPhyAddr()) + local;
        auto cfg = reinterpret_cast<__ubuf__ float*>(header.GetPhyAddr());
        if (usePrescale) {
            DividePrescaled(data, cfg, count / vec);
        } else {
            Divide(data, cfg, count / vec);
        }
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(output[off], buf[local], count);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
        slot ^= 1;
    }
    for (int i = 0; i < slots; ++i) {
        WaitFlag<HardEvent::MTE3_MTE2>(i);
    }
    PipeBarrier<PIPE_ALL>();
}
