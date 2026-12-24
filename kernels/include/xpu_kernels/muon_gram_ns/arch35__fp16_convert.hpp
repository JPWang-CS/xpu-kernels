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
#include <xpu_kernels/muon_gram_ns/arch35__norm_scale.hpp>

namespace GramConvert {
using namespace AscendC;
using GramNorm::BF;
using GramNorm::lanes;
using GramNorm::narrow;
using GramNorm::vec;
using GramNorm::widen;
constexpr uint32_t chunk = 16384;
constexpr uint32_t slots = 2;

template <class In, class Out, bool convert>
__simd_vf__ inline void Transform(__ubuf__ In* src, __ubuf__ Out* dst, __ubuf__ float* info, uint16_t repeats)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> factor;
    if constexpr (convert) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, info + 2);
    } else {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, info + 3);
        Reg::Muls(factor, factor, 1.0f / 64.0f, mask);
    }
    for (uint16_t i = 0; i < repeats; ++i) {
        Reg::RegTensor<float> value;
        if constexpr (convert) {
            Reg::RegTensor<BF> packed;
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(packed, src + i * vec);
            Reg::Cast<float, BF, widen>(value, packed, mask);
        } else {
            Reg::LoadAlign(value, src + i * vec);
        }
        Reg::Mul(value, value, factor, mask);
        Reg::RegTensor<Out> result;
        Reg::Cast<Out, float, narrow>(result, value, mask);
        Reg::StoreAlign<Out, Reg::StoreDist::DIST_PACK_B32>(dst + i * vec, result, mask);
    }
}

// Reload the stored half values after the producer VF. Each lane keeps a sticky failure bit.
__simd_vf__ inline void Check(__ubuf__ BF* original, __ubuf__ half* converted, __ubuf__ float* info,
                              __ubuf__ float* status, uint16_t repeats)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> factor, failed, one;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, info + 2);
    Reg::LoadAlign(failed, status);
    Reg::Duplicate(one, 1.0f, mask);
    for (uint16_t i = 0; i < repeats; ++i) {
        Reg::RegTensor<BF> bf;
        Reg::RegTensor<half> fp;
        Reg::RegTensor<float> x, restored;
        Reg::MaskReg equal;
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(bf, original + i * vec);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(fp, converted + i * vec);
        Reg::Cast<float, BF, widen>(x, bf, mask);
        Reg::Cast<float, half, widen>(restored, fp, mask);
        Reg::Div(restored, restored, factor, mask);
        Reg::Compare<float, CMPMODE::EQ>(equal, restored, x, mask);
        Reg::Select(failed, failed, one, equal);
    }
    Reg::StoreAlign<float>(status, failed, mask);
}

template <class In, class Out, bool convert>
__aicore__ inline void Run(GM_ADDR input, GM_ADDR output, GM_ADDR ws, uint64_t size, int block, int blocks)
{
    constexpr uint32_t elements = slots * chunk;
    constexpr uint32_t header = elements * (sizeof(In) + sizeof(Out));
    GlobalTensor<In> src;
    GlobalTensor<Out> dst;
    GlobalTensor<float> info;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ In*>(input), size);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(output), size);
    info.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws), 8);
    LocalTensor<In> values(TPosition::VECIN, 0, elements);
    LocalTensor<Out> result(TPosition::VECOUT, elements * sizeof(In), elements);
    LocalTensor<float> config(TPosition::VECIN, header, 8);
    LocalTensor<float> status(TPosition::VECOUT, header + 32, 2 * lanes);
    DataCopy(config, info, 8);
    if constexpr (convert) {
        Duplicate(status, 0.f, 2 * lanes);
        PipeBarrier<PIPE_V>();
    }
    for (int i = 0; i < slots; ++i)
        SetFlag<HardEvent::MTE3_MTE2>(i);
    int slot = 0;
    const uint64_t stride = static_cast<uint64_t>(blocks) * chunk;
    for (uint64_t off = static_cast<uint64_t>(block) * chunk; off < size; off += stride) {
        const uint32_t count = size - off < chunk ? size - off : chunk;
        const uint32_t local = slot * chunk;
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(values[local], src[off], count);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        auto from = reinterpret_cast<__ubuf__ In*>(values.GetPhyAddr()) + local;
        auto to = reinterpret_cast<__ubuf__ Out*>(result.GetPhyAddr()) + local;
        auto control = reinterpret_cast<__ubuf__ float*>(config.GetPhyAddr());
        Transform<In, Out, convert>(from, to, control, count / vec);
        if constexpr (convert) {
            PipeBarrier<PIPE_V>();
            Check(from, to, control, reinterpret_cast<__ubuf__ float*>(status.GetPhyAddr()), count / vec);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(dst[off], result[local], count);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
        slot ^= 1;
    }
    if constexpr (convert) {
        const uint32_t step = blocks * lanes;
        const uint32_t first = block * lanes;
        GlobalTensor<float> partial;
        partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + NS::CONTROL_BYTES + 6 * size), 2 * step);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(partial[first], status, lanes);
        DataCopy(partial[first + step], status[lanes], lanes);
    }
    for (int i = 0; i < slots; ++i)
        WaitFlag<HardEvent::MTE3_MTE2>(i);
    PipeBarrier<PIPE_ALL>();
}
} // namespace GramConvert

__aicore__ inline void ExactConvert(GM_ADDR src, GM_ADDR ws, int m, int k, int block, int blocks)
{
    const uint64_t size = static_cast<uint64_t>(m) * k;
    GramConvert::Run<bfloat16_t, half, true>(src, ws + NS::CONTROL_BYTES + 4 * size, ws, size, block, blocks);
}

namespace GramState {
using namespace AscendC;
using GramNorm::lanes;
using GramNorm::narrow;
using GramNorm::vec;
constexpr uint32_t chunk = 8192;
constexpr uint32_t slots = 2;

// Each register covers one half of the 128 partial sums consumed by Combine.
template <bool advance>
__simd_vf__ inline void Update(__ubuf__ float* acc, __ubuf__ float* transposed, __ubuf__ half* out,
                               __ubuf__ float* info, __ubuf__ float* sums, uint16_t rows)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<float> sum, scale;
    Reg::LoadAlign(sum, sums);
    if constexpr (!advance) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, info + 6);
        Reg::Mul(scale, scale, scale, mask);
    }
    for (uint16_t i = 0; i < rows; ++i) {
        const uint32_t j = i * lanes;
        Reg::RegTensor<float> value, other, square;
        Reg::LoadAlign(value, acc + j);
        if constexpr (advance) {
            Reg::LoadAlign(other, transposed + j);
            Reg::Add(value, value, other, mask);
            Reg::Muls(value, value, 0.5f, mask);
        } else {
            Reg::Mul(value, value, scale, mask);
        }
        Reg::Mul(square, value, value, mask);
        Reg::Add(sum, sum, square, mask);
        Reg::RegTensor<half> result;
        Reg::Cast<half, float, narrow>(result, value, mask);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(out + j, result, mask);
    }
    Reg::StoreAlign<float>(sums, sum, mask);
}

template <bool advance>
__aicore__ inline void Run(GM_ADDR ws, int m, int k, int block, int blocks)
{
    constexpr int bank = slots * chunk * sizeof(float);
    constexpr int header = 2 * bank + slots * chunk * sizeof(half);
    const uint64_t size = static_cast<uint64_t>(m) * m;
    const uint32_t step = blocks * lanes;
    const uint32_t first = block * lanes;
    GM_ADDR acc = ws + NS::CONTROL_BYTES;
    GM_ADDR partial = acc + 6ULL * m * k;
    GM_ADDR plane = partial + NS::CONTROL_BYTES;
    GlobalTensor<float> src, mirror, info, scratch;
    GlobalTensor<half> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(acc), size);
    scratch.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial), 2 * step);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(plane), size);
    LocalTensor<float> left(TPosition::VECIN, 0, slots * chunk);
    LocalTensor<float> right(TPosition::VECIN, bank, slots * chunk);
    LocalTensor<half> result(TPosition::VECOUT, 2 * bank, slots * chunk);
    LocalTensor<float> config(TPosition::VECIN, header, 8);
    LocalTensor<float> sums(TPosition::VECOUT, header + 32, 2 * lanes);
    if constexpr (advance) {
        mirror.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(plane + 6 * size * sizeof(half)), size);
    } else {
        info.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws), 8);
        DataCopy(config, info, 8);
    }
    Duplicate(sums, 0.f, 2 * lanes);
    PipeBarrier<PIPE_V>();
    for (int s = 0; s < slots; ++s)
        SetFlag<HardEvent::MTE3_MTE2>(s);
    int slot = 0;
    const uint64_t stride = static_cast<uint64_t>(blocks) * chunk;
    for (uint64_t off = static_cast<uint64_t>(block) * chunk; off < size; off += stride) {
        const uint32_t count = size - off < chunk ? size - off : chunk;
        const uint32_t local = slot * chunk;
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(left[local], src[off], count);
        if constexpr (advance)
            DataCopy(right[local], mirror[off], count);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        auto l = reinterpret_cast<__ubuf__ float*>(left.GetPhyAddr()) + local;
        auto r = reinterpret_cast<__ubuf__ float*>(right.GetPhyAddr()) + local;
        auto out = reinterpret_cast<__ubuf__ half*>(result.GetPhyAddr()) + local;
        auto control = reinterpret_cast<__ubuf__ float*>(config.GetPhyAddr());
        auto part = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
        Update<advance>(l, r, out, control, part, count / lanes);
        Update<advance>(l + vec, r + vec, out + vec, control, part + vec, count / lanes);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(dst[off], result[local], count);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
        slot ^= 1;
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(scratch[first], sums, lanes);
    DataCopy(scratch[step + first], sums[lanes], lanes);
    for (int s = 0; s < slots; ++s)
        WaitFlag<HardEvent::MTE3_MTE2>(s);
    PipeBarrier<PIPE_ALL>();
}
} // namespace GramState

__aicore__ inline void StateVector(GM_ADDR ws, int m, int k, bool advance, int block, int blocks)
{
    if (advance) {
        GramState::Run<true>(ws, m, k, block, blocks);
    } else {
        GramState::Run<false>(ws, m, k, block, blocks);
    }
}
