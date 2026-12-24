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
#include <xpu_kernels/muon_gram_ns/arch35__fp16_convert.hpp>

namespace DirectFinal {
using namespace AscendC;
using GramNorm::BF;

__aicore__ inline void ConsumePass(GM_ADDR output, GM_ADDR ws, int rows, int cols, int cores, int tile, int tasks,
                                   int child)
{
    constexpr int strip = 8192;
    constexpr int slots = 2;
    constexpr int configSize = 8;
    const int columns = cols / tile;
    const int core = GetBlockIdx() / 2;
    const GramCube::Work work(tasks, child >= 0 ? 0 : core, child >= 0 ? 1 : cores);
    if (work.begin == work.end)
        return;

    // Fixpipe owns one FP32 half-tile until both peers acknowledge consumption.
    const int halfTile = tile / 2;
    const int subRow = GetSubBlockIdx() == 0 ? 0 : halfTile;
    const int elements = tile * halfTile;
    const int offset = elements * sizeof(float);
    LocalTensor<float> product(TPosition::VECIN, 0, elements);
    LocalTensor<BF> result(TPosition::VECOUT, offset, slots * strip);
    LocalTensor<float> config(TPosition::VECIN, offset + slots * strip * sizeof(BF), configSize);
    GlobalTensor<float> info;
    GlobalTensor<BF> dst;
    info.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws), configSize);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(output), static_cast<uint64_t>(rows) * cols);
    DataCopy(config, info, configSize);
    SetFlag<HardEvent::MTE2_V>(0);
    const uint16_t height = strip / tile;
    const uint16_t width = tile / 16;
    const uint16_t gap = (cols - tile) / 16;
    DataCopyParams store{height, width, 0, gap};
    for (int i = 0; i < slots; ++i)
        SetFlag<HardEvent::MTE3_V>(i);
    WaitFlag<HardEvent::MTE2_V>(0);
    int bank = 0;
    for (int task = work.begin; task < work.end; ++task) {
        const int index = child >= 0 ? child :
                                       GramCube::WideIndex(task - work.begin, core, cores, rows / tile, columns);
        const int row = index / columns * tile + subRow;
        const int col = index % columns * tile;
        CrossCoreWaitFlag<GramCube::PEER, PIPE_V>(GramCube::READY);
        for (int part = 0; part < halfTile; part += height) {
            const int local = bank * strip;
            WaitFlag<HardEvent::MTE3_V>(bank);
            GramConvert::Transform<float, BF, false>(
                reinterpret_cast<__ubuf__ float*>(product.GetPhyAddr()) + part * tile,
                reinterpret_cast<__ubuf__ BF*>(result.GetPhyAddr()) + local,
                reinterpret_cast<__ubuf__ float*>(config.GetPhyAddr()), strip / GramNorm::vec);
            if (part + height == halfTile)
                CrossCoreSetFlag<GramCube::PEER, PIPE_V>(GramCube::DONE);
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            DataCopy(dst[static_cast<uint64_t>(row + part) * cols + col], result[local], store);
            SetFlag<HardEvent::MTE3_V>(bank);
            bank ^= 1;
        }
    }
    for (int i = 0; i < slots; ++i)
        WaitFlag<HardEvent::MTE3_V>(i);
}

__aicore__ inline void Consume(GM_ADDR output, GM_ADDR ws, int rows, int cols, int cores)
{
    const GramCube::WidePlan plan(rows, cols, GetBlockIdx() / 2, cores);
    if (plan.tasks > 0) {
        ConsumePass(output, ws, rows, cols, cores, plan.tile, plan.tasks, -1);
    }
    if (plan.child >= 0) {
        PipeBarrier<PIPE_ALL>();
        ConsumePass(output, ws, rows, cols, cores, 128, 1, plan.child);
    }
}
} // namespace DirectFinal
