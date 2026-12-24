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
#include <xpu_kernels/muon_gram_ns/arch35__matmul_cube.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__wide_update.hpp>

namespace SquareWeight {
using namespace AscendC;
using GramNorm::BF;
using GramNorm::narrow;
using GramNorm::vec;
using GramNorm::widen;

constexpr int strip = 8192;
constexpr int slots = 2;
constexpr int productBytes = 256 * 128 * sizeof(float);
constexpr int bankBytes = slots * strip * sizeof(BF);
constexpr int quadrants = 4;

struct Plan {
    int tile, cols, main, tail;

    __aicore__ inline Plan(int m, int cores)
    {
        tile = CubeTile(m, m);
        cols = m / tile;
        main = cols * (cols + 1) / 2;
        const int extra = main % cores;
        tail = tile == 256 && quadrants * extra <= 3 * cores ? extra : 0;
        main -= tail;
    }

    __aicore__ inline int Child(int task)
    {
        const int parent = GramCube::SymIndex<8>(main + task / quadrants, cols, 0);
        const int row = 2 * (parent / cols) + task % quadrants / 2;
        const int col = 2 * (parent % cols) + task % 2;
        return row > col ? -1 : row * (2 * cols) + col;
    }
};

template <bool fp32>
__simd_vf__ inline void Weight(__ubuf__ float* product, __ubuf__ BF* x, float b, float c, uint16_t repeats)
{
    uint32_t active = vec;
    auto mask = Reg::UpdateMask<float>(active);
    for (uint16_t i = 0; i < repeats; ++i) {
        const uint32_t j = i * vec;
        Reg::RegTensor<float> r, s;
        Reg::RegTensor<BF> packed, out;
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + j);
        Reg::Cast<float, BF, widen>(r, packed, mask);
        Reg::LoadAlign(s, product + j);
        if constexpr (!fp32) {
            Reg::RegTensor<BF> square;
            Reg::Cast<BF, float, narrow>(square, s, mask);
            Reg::Cast<float, BF, widen>(s, square, mask);
        }
        Reg::Muls(s, s, c, mask);
        if constexpr (!fp32) {
            Reg::RegTensor<BF> scaled;
            Reg::Cast<BF, float, narrow>(scaled, s, mask);
            Reg::Cast<float, BF, widen>(s, scaled, mask);
        }
        if constexpr (fp32) {
            Reg::Muls(r, r, b, mask);
            Reg::Add(s, s, r, mask);
        } else {
            Reg::Axpy(s, r, b, mask);
        }
        Reg::Cast<BF, float, narrow>(out, s, mask);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(x + j, out, mask);
    }
}

__aicore__ inline void Mirror(LocalTensor<BF> src, LocalTensor<BF> dst, int tile, int rows)
{
    constexpr int side = 16;
    const uint8_t repeats = tile / side;
    const uint16_t step = rows;
    for (int band = 0; band < rows; band += side) {
        uint64_t from[side], to[side];
        for (int i = 0; i < side; ++i) {
            from[i] = src[(band + i) * tile].GetPhyAddr();
            to[i] = dst[i * rows + band].GetPhyAddr();
        }
        TransDataTo5HD<BF>(to, from, {false, false, repeats, step, 1});
    }
}

__aicore__ inline void Consume(GM_ADDR gram, GM_ADDR weighted, int m, int cores, int tile, int count, int child,
                               bool fp32, float b, float c, int core)
{
    const int cols = m / tile;
    const int halfTile = tile / 2;
    const int sub = GetSubBlockIdx() == 0 ? 0 : halfTile;
    const uint16_t height = strip / tile;
    const uint16_t width = tile / 16;
    const uint16_t gap = (m - tile) / 16;
    const uint16_t lowerRows = tile;
    const uint16_t lowerWidth = height / 16;
    const uint16_t lowerGap = (m - height) / 16;
    DataCopyParams load{height, width, gap, 0};
    DataCopyParams store{height, width, 0, gap};
    DataCopyParams reflect{lowerRows, lowerWidth, 0, lowerGap};
    GlobalTensor<BF> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(gram), static_cast<uint64_t>(m) * m);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(weighted), static_cast<uint64_t>(m) * m);
    LocalTensor<float> product(TPosition::VECIN, 0, tile * halfTile);
    LocalTensor<BF> data(TPosition::VECIN, productBytes, slots * strip);
    LocalTensor<BF> mirror(TPosition::VECOUT, productBytes + bankBytes, slots * strip);
    int bank = 0;
    for (int s = 0; s < slots; ++s)
        SetFlag<HardEvent::MTE3_MTE2>(s);
    for (int i = 0; i < count; ++i) {
        const int index = child >= 0 ? child : GramCube::SymIndex<8>(i * cores + core, cols, 0);
        const int row = index / cols * tile;
        const int col = index % cols * tile;
        for (int part = 0; part < halfTile; part += height) {
            const uint64_t off = static_cast<uint64_t>(row + sub + part) * m + col;
            const int local = bank * strip;
            WaitFlag<HardEvent::MTE3_MTE2>(bank);
            DataCopy(data[local], src[off], load);
            SetFlag<HardEvent::MTE2_V>(bank);
            if (part == 0)
                CrossCoreWaitFlag<GramCube::PEER, PIPE_V>(GramCube::READY);
            WaitFlag<HardEvent::MTE2_V>(bank);
            auto p = reinterpret_cast<__ubuf__ float*>(product.GetPhyAddr()) + part * tile;
            auto x = reinterpret_cast<__ubuf__ BF*>(data.GetPhyAddr()) + local;
            if (fp32)
                Weight<true>(p, x, b, c, strip / vec);
            else
                Weight<false>(p, x, b, c, strip / vec);
            if (part + height == halfTile)
                CrossCoreSetFlag<GramCube::PEER, PIPE_V>(GramCube::DONE);
            if (row != col) {
                PipeBarrier<PIPE_V>();
                Mirror(data[local], mirror[local], tile, height);
            }
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            DataCopy(dst[off], data[local], store);
            if (row != col) {
                const uint64_t lower = static_cast<uint64_t>(col) * m + row + sub + part;
                DataCopy(dst[lower], mirror[local], reflect);
            }
            SetFlag<HardEvent::MTE3_MTE2>(bank);
            bank ^= 1;
        }
    }
    for (int s = 0; s < slots; ++s)
        WaitFlag<HardEvent::MTE3_MTE2>(s);
    PipeBarrier<PIPE_ALL>();
}

template <int depth>
__aicore__ inline void Produce(GM_ADDR gram, int m, int cores, Plan plan, int core)
{
    if (plan.main > 0) {
        GramCube::RunPanels<depth, BF, float, true>(gram, gram, nullptr, m, m, m, false, true, core, cores, true,
                                                    nullptr, plan.main);
    }
    for (int task = core; task < quadrants * plan.tail; task += cores) {
        const int child = plan.Child(task);
        if (child < 0)
            continue;
        GramCube::RunPanels<depth, BF, float, true>(gram, gram, nullptr, m, m, m, false, true, 0, 1, false, nullptr, 1,
                                                    child);
    }
}

template <class Chain>
__aicore__ inline void Run(Chain& ns, GM_ADDR weighted, bool fp32)
{
    const int m = ns.m;
    const int cores = ns.cores;
    GM_ADDR gram = ns.Plane(0);
    Plan plan(m, cores);
    if ASCEND_IS_AIC {
        const int core = GetBlockIdx();
        if (m % GramCube::LONG_PANEL == 0)
            Produce<GramCube::LONG_PANEL>(gram, m, cores, plan, core);
        else
            Produce<GramCube::PANEL>(gram, m, cores, plan, core);
    }
    if ASCEND_IS_AIV {
        const int core = GetBlockIdx() / 2;
        const GramCube::Work work(plan.main, core, cores);
        if (work.end > work.begin) {
            Consume(gram, weighted, m, cores, plan.tile, work.end - work.begin, -1, fp32, ns.b, ns.c, core);
        }
        for (int task = core; task < quadrants * plan.tail; task += cores) {
            const int child = plan.Child(task);
            if (child < 0)
                continue;
            Consume(gram, weighted, m, cores, 128, 1, child, fp32, ns.b, ns.c, core);
        }
    }
    ns.FinishVector();
}
} // namespace SquareWeight
