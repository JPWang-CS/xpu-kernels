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
#include <xpu_kernels/muon_gram_ns/arch35__matmul_cube.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__norm_scale.hpp>

namespace WideUpdate {
using namespace AscendC;
using GramNorm::BF;
using GramNorm::narrow;
using GramNorm::vec;
using GramNorm::widen;

__simd_vf__ inline void Sum(__ubuf__ float* product, __ubuf__ BF* x, float scale, uint16_t repeats)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    for (uint16_t i = 0; i < repeats; ++i) {
        const uint32_t j = i * vec;
        Reg::RegTensor<float> p, ax;
        Reg::RegTensor<BF> input, out;
        Reg::LoadAlign(p, product + j);
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(input, x + j);
        Reg::Cast<float, BF, widen>(ax, input, mask);
        Reg::Muls(ax, ax, scale, mask);
        Reg::Add(p, p, ax, mask);
        Reg::Cast<BF, float, narrow>(out, p, mask);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(x + j, out, mask);
    }
}

__aicore__ inline void ConsumePass(GM_ADDR current, GM_ADDR next, int rows, int cols, float scale, int cores, int tile,
                                   int tasks, int child, int rawRows = 0, int rawCols = 0)
{
    constexpr int strip = 8192;
    const int columns = cols / tile;
    const int halfTile = tile / 2;
    const int stripRows = strip / tile;
    const int slotElements = tile * halfTile;
    const int core = GetBlockIdx() / 2;
    const GramCube::Work work(tasks, child >= 0 ? 0 : core, child >= 0 ? 1 : cores);
    const int subRow = GetSubBlockIdx() == 0 ? 0 : halfTile;
    GlobalTensor<BF> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(current), static_cast<uint64_t>(rows) * cols);
    const bool crop = rawRows != 0;
    const uint64_t outputSize = crop ? static_cast<uint64_t>(rawRows) * rawCols : static_cast<uint64_t>(rows) * cols;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(next), outputSize);
    LocalTensor<float> product(TPosition::VECIN, 0, slotElements);
    LocalTensor<BF> staging(TPosition::VECIN, slotElements * sizeof(float), 2 * strip);
    const uint16_t gap = (cols - tile) / 16;
    const uint16_t width = tile / 16;
    const uint16_t height = stripRows;
    DataCopyParams load{height, width, gap, 0};
    DataCopyParams store{height, width, 0, gap};
    int bank = 0;
    for (int s = 0; s < 2; ++s)
        SetFlag<HardEvent::MTE3_MTE2>(s);
    for (int task = work.begin; task < work.end; ++task) {
        const int index = child >= 0 ? child :
                                       GramCube::WideIndex(task - work.begin, core, cores, rows / tile, columns);
        const int row = index / columns * tile + subRow;
        const int col = index % columns * tile;
        for (int part = 0; part < halfTile; part += stripRows) {
            const uint64_t off = static_cast<uint64_t>(row + part) * cols + col;
            const int local = bank * strip;
            WaitFlag<HardEvent::MTE3_MTE2>(bank);
            DataCopy(staging[local], src[off], load);
            SetFlag<HardEvent::MTE2_V>(bank);
            if (part == 0)
                CrossCoreWaitFlag<GramCube::PEER, PIPE_V>(GramCube::READY);
            WaitFlag<HardEvent::MTE2_V>(bank);
            Sum(reinterpret_cast<__ubuf__ float*>(product.GetPhyAddr()) + part * tile,
                reinterpret_cast<__ubuf__ BF*>(staging.GetPhyAddr()) + local, scale, strip / vec);
            if (part + stripRows == halfTile)
                CrossCoreSetFlag<GramCube::PEER, PIPE_V>(GramCube::DONE);
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            if (!crop) {
                DataCopy(dst[off], staging[local], store);
            } else if (row + part < rawRows && col < rawCols) {
                const int h = rawRows - row - part < stripRows ? rawRows - row - part : stripRows;
                const int w = rawCols - col < tile ? rawCols - col : tile;
                DataCopyParams clipped{static_cast<uint16_t>(h), static_cast<uint16_t>(w / 16),
                                       static_cast<uint16_t>((tile - w) / 16),
                                       static_cast<uint16_t>((rawCols - w) / 16)};
                const uint64_t dstOffset = static_cast<uint64_t>(row + part) * rawCols + col;
                DataCopy(dst[dstOffset], staging[local], clipped);
            }
            SetFlag<HardEvent::MTE3_MTE2>(bank);
            bank ^= 1;
        }
    }
    for (int s = 0; s < 2; ++s)
        WaitFlag<HardEvent::MTE3_MTE2>(s);
}

__aicore__ inline void Consume(GM_ADDR current, GM_ADDR next, int rows, int cols, float scale, int cores,
                               int rawRows = 0, int rawCols = 0)
{
    const GramCube::WidePlan plan(rows, cols, GetBlockIdx() / 2, cores);
    if (plan.tasks > 0) {
        ConsumePass(current, next, rows, cols, scale, cores, plan.tile, plan.tasks, -1, rawRows, rawCols);
    }
    if (plan.child >= 0) {
        PipeBarrier<PIPE_ALL>();
        ConsumePass(current, next, rows, cols, scale, cores, 128, 1, plan.child, rawRows, rawCols);
    }
}

template <class Square>
__simd_vf__ inline void Weight(__ubuf__ BF* gram, __ubuf__ Square* square, __ubuf__ BF* dst, float b, float c,
                               uint16_t repeats)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    for (uint16_t i = 0; i < repeats; ++i) {
        const uint32_t j = i * vec;
        Reg::RegTensor<BF> r, out;
        Reg::RegTensor<float> left, right;
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(r, gram + j);
        Reg::Cast<float, BF, widen>(left, r, mask);
        if constexpr (std::is_same_v<Square, float>) {
            Reg::LoadAlign(right, square + j);
            Reg::Muls(right, right, c, mask);
        } else {
            Reg::RegTensor<BF> s, scaled;
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(s, square + j);
            Reg::Cast<float, BF, widen>(right, s, mask);
            Reg::Muls(right, right, c, mask);
            // Preserve the BF16 output of the model's in-place Muls before Axpy.
            Reg::Cast<BF, float, narrow>(scaled, right, mask);
            Reg::Cast<float, BF, widen>(right, scaled, mask);
        }
        Reg::Axpy(right, left, b, mask);
        Reg::Cast<BF, float, narrow>(out, right, mask);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(dst + j, out, mask);
    }
}

template <class Square = BF>
__aicore__ inline void Combine(GM_ADDR gram, GM_ADDR square, GM_ADDR out, int m, float b, float c, int blocks)
{
    constexpr int chunk = std::is_same_v<Square, float> ? 8192 : 16384;
    constexpr int slots = 2;
    constexpr int bank = chunk * slots * sizeof(BF);
    const uint64_t size = static_cast<uint64_t>(m) * m;
    GlobalTensor<BF> r, dst;
    GlobalTensor<Square> s;
    r.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(gram), size);
    s.SetGlobalBuffer(reinterpret_cast<__gm__ Square*>(square), size);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(out), size);
    LocalTensor<BF> x(TPosition::VECIN, 0, slots * chunk);
    LocalTensor<Square> y(TPosition::VECIN, bank, slots * chunk);
    LocalTensor<BF> z(TPosition::VECOUT, bank + slots * chunk * sizeof(Square), slots * chunk);
    int slot = 0;
    for (int i = 0; i < slots; ++i)
        SetFlag<HardEvent::MTE3_MTE2>(i);
    for (uint64_t off = static_cast<uint64_t>(GetBlockIdx()) * chunk; off < size;
         off += static_cast<uint64_t>(blocks) * chunk) {
        const int pos = slot * chunk;
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(x[pos], r[off], chunk);
        DataCopy(y[pos], s[off], chunk);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        Weight(reinterpret_cast<__ubuf__ BF*>(x.GetPhyAddr()) + pos,
               reinterpret_cast<__ubuf__ Square*>(y.GetPhyAddr()) + pos,
               reinterpret_cast<__ubuf__ BF*>(z.GetPhyAddr()) + pos, b, c, chunk / vec);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(dst[off], z[pos], chunk);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
        slot ^= 1;
    }
    for (int i = 0; i < slots; ++i)
        WaitFlag<HardEvent::MTE3_MTE2>(i);
}
} // namespace WideUpdate
