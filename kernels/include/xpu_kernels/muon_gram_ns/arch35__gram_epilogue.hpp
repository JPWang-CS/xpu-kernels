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

namespace GramEpilogue {
using namespace AscendC;
constexpr int LINEAR = 0;
constexpr int DIAGONAL = 1;
constexpr int SEED = 3;
constexpr int vec = 64;
constexpr Reg::CastTrait widen = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::UNKNOWN};
constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                   RoundMode::CAST_RINT};

template <int mode, class Out>
__simd_vf__ inline void Apply(__ubuf__ float* acc, __ubuf__ half* x, __ubuf__ half* y, __ubuf__ Out* out,
                              uint16_t repeats, int diag, int pitch, float a, float b, float c)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<int32_t> lane;
    if constexpr (mode == DIAGONAL) {
        Reg::Arange(lane, 0);
    }
    for (uint16_t i = 0; i < repeats; ++i) {
        const int j = i * vec;
        Reg::RegTensor<float> value, term;
        Reg::LoadAlign(value, acc + j);
        Reg::Muls(value, value, a, mask);
        Reg::RegTensor<half> packed;
        if (b != 0.f) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + j);
            Reg::Cast<float, half, widen>(term, packed, mask);
            Reg::Muls(term, term, b, mask);
            Reg::Add(value, value, term, mask);
        }
        if constexpr (mode == DIAGONAL) {
            // Row-major diagonal entries are pitch=m+1 apart, at most one per vector.
            Reg::MaskReg selected;
            Reg::CompareScalar<int32_t, CMPMODE::EQ>(selected, lane, diag, mask);
            Reg::Adds(term, value, c, mask);
            Reg::Select(value, term, value, selected);
            diag -= vec;
            if (diag < 0)
                diag += pitch;
        } else if (c != 0.f) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, y + j);
            Reg::Cast<float, half, widen>(term, packed, mask);
            Reg::Muls(term, term, c, mask);
            Reg::Add(value, value, term, mask);
        }
        Reg::RegTensor<Out> result;
        Reg::Cast<Out, float, narrow>(result, value, mask);
        Reg::StoreAlign<Out, Reg::StoreDist::DIST_PACK_B32>(out + j, result, mask);
    }
}

template <int mode, class Out>
__aicore__ inline void Run(GM_ADDR acc, GM_ADDR x, GM_ADDR y, GM_ADDR out, int m, int n, float a, float b, float c,
                           int blocks)
{
    constexpr int width = 8192;
    constexpr int slots = 2;
    constexpr int bank = width * slots * sizeof(half);
    const uint64_t size = static_cast<uint64_t>(m) * n;
    const bool readX = b != 0.f;
    const bool readY = mode == LINEAR && c != 0.f;
    GlobalTensor<float> src;
    GlobalTensor<half> left, right;
    GlobalTensor<Out> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(acc), size);
    if (readX)
        left.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), size);
    if (readY || mode == SEED)
        right.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), size);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(out), size);
    LocalTensor<float> values(TPosition::VECIN, 0, slots * width);
    LocalTensor<half> lhs(TPosition::VECIN, 2 * bank, slots * width);
    LocalTensor<half> rhs(TPosition::VECIN, 3 * bank, slots * width);
    LocalTensor<Out> result(TPosition::VECOUT, 4 * bank, slots * width);
    for (int s = 0; s < slots; ++s)
        SetFlag<HardEvent::MTE3_MTE2>(s);
    int slot = 0;
    const uint64_t stride = static_cast<uint64_t>(blocks) * width;
    for (uint64_t off = static_cast<uint64_t>(GetBlockIdx()) * width; off < size; off += stride) {
        const int count = size - off < width ? static_cast<int>(size - off) : width;
        const int local = slot * width;
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(values[local], src[off], count);
        if (readX)
            DataCopy(lhs[local], left[off], count);
        if (readY)
            DataCopy(rhs[local], right[off], count);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        const int pitch = m + 1;
        const int diag = mode == DIAGONAL ? (pitch - off % pitch) % pitch : 0;
        Apply<mode, Out>(reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr()) + local,
                         reinterpret_cast<__ubuf__ half*>(lhs.GetPhyAddr()) + local,
                         reinterpret_cast<__ubuf__ half*>(rhs.GetPhyAddr()) + local,
                         reinterpret_cast<__ubuf__ Out*>(result.GetPhyAddr()) + local, count / vec, diag, pitch, a, b,
                         mode == SEED ? 0.f : c);
        if constexpr (mode == SEED) {
            // B stays rounded to half in UB. Build the second input before either writeback.
            PipeBarrier<PIPE_V>();
            Apply<LINEAR, half>(reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr()) + local,
                                reinterpret_cast<__ubuf__ half*>(result.GetPhyAddr()) + local,
                                reinterpret_cast<__ubuf__ half*>(lhs.GetPhyAddr()) + local,
                                reinterpret_cast<__ubuf__ half*>(rhs.GetPhyAddr()) + local, count / vec, 0, pitch, 0.f,
                                1.f, c);
        }
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(dst[off], result[local], count);
        if constexpr (mode == SEED)
            DataCopy(right[off], rhs[local], count);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
        slot ^= 1;
    }
    for (int s = 0; s < slots; ++s)
        WaitFlag<HardEvent::MTE3_MTE2>(s);
    PipeBarrier<PIPE_ALL>();
}
} // namespace GramEpilogue

__aicore__ inline void GramVector(GM_ADDR acc, GM_ADDR x, GM_ADDR y, GM_ADDR out, int m, int op, float a, float b,
                                  float c, int blocks)
{
    using namespace GramEpilogue;
    if (op == DIAGONAL) {
        Run<DIAGONAL, half>(acc, x, y, out, m, m, a, b, c, blocks);
    } else {
        Run<LINEAR, half>(acc, x, y, out, m, m, a, b, c, blocks);
    }
}

namespace GramEpilogue {
constexpr int pairWidth = 4096;

__simd_vf__ inline void PairTile(__ubuf__ float* acc, __ubuf__ half* inputs, __ubuf__ half* out, uint16_t repeats,
                                 int diag, int pitch, float a, float b, float c, float d, float e, float f, float bias,
                                 __ubuf__ float* minus = nullptr, int diff = 0)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<int32_t> lane;
    Reg::Arange(lane, 0);
    for (uint16_t i = 0; i < repeats; ++i) {
        const int j = i * vec;
        Reg::RegTensor<float> value, term;
        Reg::RegTensor<half> packed;
        if (a != 0.f) {
            Reg::LoadAlign(value, acc + j);
            if (diff) {
                Reg::LoadAlign(term, minus + j);
                Reg::Sub(value, value, term, mask);
            }
            Reg::Muls(value, value, a, mask);
        } else {
            Reg::Duplicate(value, 0.f, mask);
        }
        if (b != 0.f) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, inputs + j);
            Reg::Cast<float, half, widen>(term, packed, mask);
            Reg::Muls(term, term, b, mask);
            Reg::Add(value, value, term, mask);
        }
        if (c != 0.f) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, inputs + 1 * pairWidth + j);
            Reg::Cast<float, half, widen>(term, packed, mask);
            Reg::Muls(term, term, c, mask);
            Reg::Add(value, value, term, mask);
        }
        if (d != 0.f) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, inputs + 2 * pairWidth + j);
            Reg::Cast<float, half, widen>(term, packed, mask);
            Reg::Muls(term, term, d, mask);
            Reg::Add(value, value, term, mask);
        }
        if (e != 0.f) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, inputs + 3 * pairWidth + j);
            Reg::Cast<float, half, widen>(term, packed, mask);
            Reg::Muls(term, term, e, mask);
            Reg::Add(value, value, term, mask);
        }
        if (f != 0.f) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, inputs + 4 * pairWidth + j);
            Reg::Cast<float, half, widen>(term, packed, mask);
            Reg::Muls(term, term, f, mask);
            Reg::Add(value, value, term, mask);
        }
        if (bias != 0.f) {
            Reg::MaskReg selected;
            Reg::CompareScalar<int32_t, CMPMODE::EQ>(selected, lane, diag, mask);
            Reg::Adds(term, value, bias, mask);
            Reg::Select(value, term, value, selected);
            diag -= vec;
            if (diag < 0)
                diag += pitch;
        }
        Reg::Cast<half, float, narrow>(packed, value, mask);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(out + j, packed, mask);
    }
}
} // namespace GramEpilogue

__aicore__ inline void PairVector(GM_ADDR acc, GM_ADDR x0, GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR x4, GM_ADDR out,
                                  int m, float a, float b, float c, float d, float e, float f, float diag, int blocks,
                                  GM_ADDR second = nullptr)
{
    using namespace GramEpilogue;
    constexpr int slots = 2;
    constexpr int inputs = 5;
    constexpr int bank = slots * pairWidth * sizeof(half);
    const uint64_t size = static_cast<uint64_t>(m) * m;
    GlobalTensor<float> source, loss;
    if (second)
        loss.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(second), size);
    GlobalTensor<half> in0, in1, in2, in3, in4, dst;
    if (a != 0.f)
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(acc), size);
    if (b != 0.f)
        in0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x0), size);
    if (c != 0.f)
        in1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x1), size);
    if (d != 0.f)
        in2.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x2), size);
    if (e != 0.f)
        in3.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x3), size);
    if (f != 0.f)
        in4.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x4), size);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out), size);
    LocalTensor<float> minus(TPosition::VECIN, (3 + inputs) * bank, slots * pairWidth);
    LocalTensor<float> sums(TPosition::VECIN, 0, slots * pairWidth);
    LocalTensor<half> data(TPosition::VECIN, 2 * bank, slots * inputs * pairWidth);
    LocalTensor<half> result(TPosition::VECOUT, (2 + inputs) * bank, slots * pairWidth);
    for (int s = 0; s < slots; ++s)
        SetFlag<HardEvent::MTE3_MTE2>(s);
    int slot = 0;
    const uint64_t stride = static_cast<uint64_t>(blocks) * pairWidth;
    for (uint64_t off = static_cast<uint64_t>(GetBlockIdx()) * pairWidth; off < size; off += stride) {
        const int count = size - off < pairWidth ? static_cast<int>(size - off) : pairWidth;
        const int local = slot * pairWidth;
        const int start = local * inputs;
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        if (second)
            DataCopy(minus[local], loss[off], count);
        if (a != 0.f)
            DataCopy(sums[local], source[off], count);
        if (b != 0.f)
            DataCopy(data[start], in0[off], count);
        if (c != 0.f)
            DataCopy(data[start + 1 * pairWidth], in1[off], count);
        if (d != 0.f)
            DataCopy(data[start + 2 * pairWidth], in2[off], count);
        if (e != 0.f)
            DataCopy(data[start + 3 * pairWidth], in3[off], count);
        if (f != 0.f)
            DataCopy(data[start + 4 * pairWidth], in4[off], count);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        const int pitch = m + 1;
        const int next = (pitch - off % pitch) % pitch;
        PairTile(reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr()) + local,
                 reinterpret_cast<__ubuf__ half*>(data.GetPhyAddr()) + start,
                 reinterpret_cast<__ubuf__ half*>(result.GetPhyAddr()) + local, count / vec, next, pitch, a, b, c, d, e,
                 f, diag, reinterpret_cast<__ubuf__ float*>(minus.GetPhyAddr()) + local, second != nullptr);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(dst[off], result[local], count);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
        slot ^= 1;
    }
    for (int s = 0; s < slots; ++s)
        WaitFlag<HardEvent::MTE3_MTE2>(s);
    PipeBarrier<PIPE_ALL>();
}
