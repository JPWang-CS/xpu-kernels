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
#include <kernel_struct_fixpipe.h>

namespace Fp8Panels {
using namespace AscendC;
using BF = bfloat16_t;

#if defined(__DAV_CUBE__)
constexpr FixpipeConfig CubeToGm = {CO2Layout::ROW_MAJOR, false};
__aicore__ inline uint32_t L1ASlot(uint32_t s)
{
    return s < 2U ? s + 3U : s % 3U;
}
__aicore__ inline void FourRegionCube(
    GM_ADDR memory, GM_ADDR keyWeights, GM_ADDR valueWeights, GM_ADDR keyCache, GM_ADDR sharedValue, GM_ADDR progress,
    uint32_t rows, uint32_t h
)
{
    constexpr uint32_t tileRows = 256, regions = 4, steps = kMemoryWidth / 256U;
    constexpr bool lowerHalf = true;
    const uint32_t groupCount = (rows + 255U) / 256U;
    constexpr uint32_t epoch = 1U;
    const uint32_t core = GetBlockIdx(), n = h / 256;
    TPipe pipe;
    auto inputFree = pipe.AllocEventID<HardEvent::M_MTE1>();
    auto upperFree = pipe.AllocEventID<HardEvent::M_MTE1>();
    TBuf<TPosition::A1> aa[5];
    TBuf<TPosition::B1> bb[3];
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> cc[4];
    // 2 resident A tiles plus 3 rotating A/B pairs fit 512 KiB.
    for (uint32_t s = 0; s < 5; ++s)
        pipe.InitBuffer(aa[s], 65536);
    for (uint32_t s = 0; s < 3; ++s)
        pipe.InitBuffer(bb[s], 65536);
    pipe.InitBuffer(a2, 65536);
    pipe.InitBuffer(b2, 65536);
    for (uint32_t q = 0; q < regions; ++q)
        pipe.InitBuffer(cc[q], 65536);
    LocalTensor<fp8_e4m3fn_t> al1[5];
    LocalTensor<fp8_e4m3fn_t> bl1[3] = {
        bb[0].Get<fp8_e4m3fn_t>(), bb[1].Get<fp8_e4m3fn_t>(), bb[2].Get<fp8_e4m3fn_t>()
    };
    for (uint32_t s = 0; s < 5; ++s) {
        al1[s] = aa[s].Get<fp8_e4m3fn_t>();
    }
    auto al0 = a2.Get<fp8_e4m3fn_t>();
    auto bl0 = b2.Get<fp8_e4m3fn_t>();
    LocalTensor<float> c[4];
    for (uint32_t q = 0; q < regions; ++q) {
        c[q] = cc[q].Get<float>();
        SetFlag<HardEvent::FIX_M>(q);
    }
    GlobalTensor<bfloat16_t> out, kout;
    GlobalTensor<fp8_e4m3fn_t> ag, vAll, kAll;
    vAll.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)valueWeights);
    kAll.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)keyWeights);
    ag.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)memory);
    kout.SetGlobalBuffer((__gm__ bfloat16_t*)keyCache);
    out.SetGlobalBuffer((__gm__ bfloat16_t*)sharedValue);
    LoadData2DParamsV2 la{}, lb{};
    la.mStep = 8;
    la.kStep = 8;
    la.srcStride = tileRows / 16U;
    la.dstStride = 8;
    la.ifTranspose = false;
    constexpr uint32_t bOffset = 32768;
    lb.mStep = 16;
    lb.kStep = 4;
    lb.srcStride = 16;
    lb.dstStride = 8;
    lb.ifTranspose = true;

    auto completed = (__gm__ volatile uint32_t*)progress + core * EngramWorkspace::kControlWords;
    for (uint32_t group = 0; group < groupCount; ++group) {
        const uint32_t row0 = group * 256U;
        const uint32_t count = 5U * n;
        const uint32_t first = (core + 32U - (group * count) % 32U) % 32U;
        for (uint32_t task = first, panel = 0; task < count; task += 32U, ++panel) {
            const int stream = static_cast<int>(task / n) - 1;
            const uint32_t col = (task % n) * 256U;
            GlobalTensor<fp8_e4m3fn_t> wg;
            wg.SetGlobalBuffer(
                stream < 0 ? (__gm__ fp8_e4m3fn_t*)valueWeights
                           : (__gm__ fp8_e4m3fn_t*)keyWeights + static_cast<uint64_t>(stream) * kMemoryWidth * h
            );
            // AIC assignment is (group * 70 + task) % 32. Advance to the
            // next owned panel even when it belongs to the next 256 rows.
            const bool wrap = task + 32U >= count;
            const uint32_t nextTask = task + 32U - (wrap ? count : 0U);
            const bool hasNext = !wrap || group + 1U < groupCount;
            const int nextStream = static_cast<int>(nextTask / n) - 1;
            const uint32_t nextCol = (nextTask % n) * 256U;
            // Logical [M,K] and [K,N] already contain contiguous 256x256 NZ tiles.
            if (!panel && group == 0U) {
                for (uint32_t k = 0; k < 3; ++k) {
                    DataCopy(al1[L1ASlot(k)], ag[row0 * kMemoryWidth + k * 65536U], 65536U);
                    DataCopy(bl1[k], wg[col * kMemoryWidth + k * 65536U], 65536U);
                    SetFlag<HardEvent::MTE2_MTE1>(k);
                }
            }
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            LoadData(al0, al1[L1ASlot(0)], la);
            LoadData(bl0, bl1[0], lb);
            SetFlag<HardEvent::MTE1_M>(0);
            if (lowerHalf) {
                LoadData(al0[32768], al1[L1ASlot(0)][128 * 32], la);
            }
            LoadData(bl0[32768], bl1[0][bOffset], lb);
            SetFlag<HardEvent::MTE1_M>(1);
            SetFlag<HardEvent::MTE1_MTE2>(0);
            for (uint32_t step = 0; step < steps; ++step) {
                uint32_t slot = step % 3;
                // A0/B0 were prepared after the previous q2. The other halves wait only q3.
                if (step) {
                    WaitFlag<HardEvent::M_MTE1>(upperFree);
                    if (lowerHalf) {
                        LoadData(al0[32768], al1[L1ASlot(step)][128 * 32], la);
                    }
                    LoadData(bl0[32768], bl1[slot][bOffset], lb);
                    SetFlag<HardEvent::MTE1_M>(1);
                    SetFlag<HardEvent::MTE1_MTE2>(slot);
                }
                if (step + 3 < steps) {
                    WaitFlag<HardEvent::MTE1_MTE2>(slot);
                    DataCopy(al1[L1ASlot(step + 3)], ag[row0 * kMemoryWidth + (step + 3) * 65536U], 65536U);
                    DataCopy(bl1[slot], wg[col * kMemoryWidth + (step + 3) * 65536U], 65536U);
                    SetFlag<HardEvent::MTE2_MTE1>(slot);
                }
                if (step + 3 >= steps && hasNext) {
                    WaitFlag<HardEvent::MTE1_MTE2>(slot);
                    // At K=12,13,14, MTE1 has released both A[0:2] and the current B slot.
                    // Reload the resident pair only at a group boundary.
                    if (wrap || slot == 2U)
                        DataCopy(
                            al1[L1ASlot(slot)], ag[(row0 + (wrap ? 256U : 0U)) * kMemoryWidth + slot * 65536U], 65536U
                        );
                    const uint64_t off = static_cast<uint64_t>(slot) * 65536U + nextCol * kMemoryWidth;
                    if (nextStream < 0)
                        DataCopy(bl1[slot], vAll[off], 65536U);
                    else
                        DataCopy(bl1[slot], kAll[static_cast<uint64_t>(nextStream) * h * kMemoryWidth + off], 65536U);
                    SetFlag<HardEvent::MTE2_MTE1>(slot);
                }
                WaitFlag<HardEvent::MTE1_M>(0);
                if (!step)
                    WaitFlag<HardEvent::FIX_M>(0);
                Mmad(c[0], al0, bl0, MmadParams(128, 128, 256, 0, false, step == 0));
                if (step + 1 == steps)
                    SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::MTE1_M>(1);
                if (!step)
                    WaitFlag<HardEvent::FIX_M>(1);
                Mmad(c[1], al0, bl0[32768], MmadParams(128, 128, 256, 0, false, step == 0));
                if (step + 1 == steps)
                    SetFlag<HardEvent::M_FIX>(1);
                if (lowerHalf) {
                    if (!step)
                        WaitFlag<HardEvent::FIX_M>(2);
                    Mmad(c[2], al0[32768], bl0, MmadParams(128, 128, 256, 0, false, step == 0));
                    if (step + 1 == steps)
                        SetFlag<HardEvent::M_FIX>(2);
                }
                if (step + 1 < steps) {
                    SetFlag<HardEvent::M_MTE1>(inputFree);
                    WaitFlag<HardEvent::M_MTE1>(inputFree);
                    WaitFlag<HardEvent::MTE2_MTE1>((slot + 1U) % 3U);
                    LoadData(al0, al1[L1ASlot(step + 1)], la);
                    LoadData(bl0, bl1[(slot + 1U) % 3U], lb);
                    SetFlag<HardEvent::MTE1_M>(0);
                }
                if (lowerHalf) {
                    if (!step)
                        WaitFlag<HardEvent::FIX_M>(3);
                    Mmad(c[3], al0[32768], bl0[32768], MmadParams(128, 128, 256, 0, false, step == 0));
                    if (step + 1 == steps)
                        SetFlag<HardEvent::M_FIX>(3);
                }
                SetFlag<HardEvent::M_MTE1>(upperFree);
            }
            // Complete the last q3 read before the next panel primes either L0 half.
            WaitFlag<HardEvent::M_MTE1>(upperFree);
            if (!hasNext) {
                WaitFlag<HardEvent::MTE1_MTE2>(0);
                WaitFlag<HardEvent::MTE1_MTE2>(1);
                WaitFlag<HardEvent::MTE1_MTE2>(2);
            }
            for (uint32_t q = 0; q < regions; ++q) {
                WaitFlag<HardEvent::M_FIX>(q);
                FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
                p.nSize = 128;
                p.mSize = 128;
                p.srcStride = 128;
                p.dstStride = stream < 0 ? h : 4 * h;
                p.quantPre = QuantMode_t::F322BF16;
                if (stream < 0)
                    Fixpipe<bfloat16_t, float, CubeToGm>(
                        out[(row0 + (q / 2) * 128) * h + col + (q % 2) * 128], c[q], p
                    );
                else
                    Fixpipe<bfloat16_t, float, CubeToGm>(
                        kout[(((q / 2) * 128 + row0) * 4 + stream) * h + col + (q % 2) * 128], c[q], p
                    );
                SetFlag<HardEvent::FIX_M>(q);
            }
        }
        // Drain the four real Fixpipe completions before publishing a monotone row watermark.
        for (uint32_t q = 0; q < 4U; ++q)
            WaitFlag<HardEvent::FIX_M>(q);
        PipeBarrier<PIPE_ALL>();
        *completed = (epoch << 8) | (group + 1U);
        FlushWord(completed);
        if (group + 1U < groupCount) {
            for (uint32_t q = 0; q < 4U; ++q)
                SetFlag<HardEvent::FIX_M>(q);
        }
    }
    pipe.ReleaseEventID<HardEvent::M_MTE1>(inputFree);
    pipe.ReleaseEventID<HardEvent::M_MTE1>(upperFree);
}

#endif

#if defined(__DAV_VEC__)
__aicore__ inline bool WaitForPanelGroup(GM_ADDR progress, uint32_t id, uint32_t epoch, uint32_t group)
{
    auto done = (__gm__ volatile uint32_t*)progress + id * EngramWorkspace::kControlWords;
    for (uint32_t spin = 0U; spin < 2000000U; ++spin) {
        FlushWord(done);
        const uint32_t mark = *done;
        if ((mark >> 8U) == epoch && (mark & 255U) > group) {
            return true;
        }
    }
    return false;
}

template <bool HasBlockNorm>
__aicore__ inline void ResidualVector(
    GM_ADDR xx, GM_ADDR hout, GM_ADDR hpost, GM_ADDR hres, GM_ADDR blockGamma, GM_ADDR keyGamma, GM_ADDR queryGamma,
    GM_ADDR postGamma, GM_ADDR residual, GM_ADDR workspace, GM_ADDR progress, uint64_t rows, uint32_t h, float epsilon
)
{
    const uint32_t id = GetBlockIdx();
    const auto layout = MakeWorkspaceLayout(rows, h);
    GlobalTensor<BF> xg, hog, keyCache, valueCache, out;
    GlobalTensor<float> hrgm, hpgm;
    GlobalTensor<float> blockGammaGm, postGammaGm;
    GlobalTensor<BF> keyGammaGm, queryGammaGm;

    xg.SetGlobalBuffer((__gm__ BF*)xx);
    hog.SetGlobalBuffer((__gm__ BF*)hout);
    hrgm.SetGlobalBuffer((__gm__ float*)hres);
    hpgm.SetGlobalBuffer((__gm__ float*)hpost);
    if constexpr (HasBlockNorm) {
        blockGammaGm.SetGlobalBuffer((__gm__ float*)blockGamma);
    }
    keyGammaGm.SetGlobalBuffer((__gm__ BF*)keyGamma);
    queryGammaGm.SetGlobalBuffer((__gm__ BF*)queryGamma);
    postGammaGm.SetGlobalBuffer((__gm__ float*)postGamma);
    valueCache.SetGlobalBuffer((__gm__ BF*)(workspace + layout.sharedValue));
    keyCache.SetGlobalBuffer((__gm__ BF*)(workspace + layout.keyCache));
    out.SetGlobalBuffer((__gm__ BF*)residual);

    constexpr uint32_t epoch = 1U;
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, 248U * 1024U);
    auto bf = arena.Get<BF>();
    auto fp = arena.Get<float>();
    // UB offsets in BF16 elements. The last h_out occupies slot 16 before Key 0.
    // Once the front pass is complete, slots 17..24 change from block gamma
    // to Value and the second Key. Key/Query gamma stay live across all groups.
    static_assert(35U * Geometry::hidden * 2U + 224U * 4U <= 248U * 1024U);
    auto blockF = fp[17U * h / 2U];
    auto value = bf[17U * h];
    auto gammaBf = bf[25U * h];
    auto postF = fp[33U * h / 2U];
    auto stats = fp[35U * h / 2U];
    auto gate = stats[64U];
    auto mse = stats[128U];
    auto coeff = stats[192U];
    auto load = pipe.AllocEventID<HardEvent::MTE2_V>();
    auto store = pipe.AllocEventID<HardEvent::V_MTE3>();
    auto outputFree = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    auto gammaFree = pipe.AllocEventID<HardEvent::V_MTE2>();
    auto nextKey = pipe.AllocEventID<HardEvent::MTE2_V>();
    DataCopy(gammaBf, keyGammaGm, 4U * h);
    DataCopy(gammaBf[4U * h], queryGammaGm, 4U * h);
    DataCopy(postF, postGammaGm, h);
    SetFlag<HardEvent::MTE2_V>(load);
    WaitFlag<HardEvent::MTE2_V>(load);

    for (uint32_t group = 0; group < (rows + 255U) / 256U; ++group) {
        const uint32_t first = group * 256U + id;
        if constexpr (HasBlockNorm) {
            DataCopy(blockF, blockGammaGm, 4U * h);
            SetFlag<HardEvent::MTE2_V>(load);
            WaitFlag<HardEvent::MTE2_V>(load);
        }
        for (uint32_t local = 0; local < 4U && first + 64U * local < rows; ++local) {
            const uint32_t r = first + 64U * local;
            auto row = bf[4U * h * local];
            DataCopy(row, xg[r * 4U * h], 4U * h);
            DataCopy(row[4U * h], hog[r * h], h);
            DataCopy(coeff, hrgm[r * 16U], 16U);
            DataCopyPad(coeff[16U], hpgm[r * 4U], DataCopyExtParams{1U, 16U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});

            SetFlag<HardEvent::MTE2_V>(load);
            WaitFlag<HardEvent::MTE2_V>(load);
            if constexpr (HasBlockNorm) {
                EngramFront::MixAndNormalizeRow(row, blockF, coeff, stats, h, epsilon);
            } else {
                EngramFront::MixResidualRow(row, coeff, h);
            }
            SetFlag<HardEvent::V_MTE2>(gammaFree);
            WaitFlag<HardEvent::V_MTE2>(gammaFree);
        }
        // Wait for just this row group. Its successor has independent GM addresses.
        for (uint32_t cube = 0; cube < 32U; ++cube) {
            if (!WaitForPanelGroup(progress, cube, epoch, group)) {
                ascendc_assert(false, "Panel ready timeout, core=%u group=%u", cube, group);
                return;
            }
        }
        for (uint32_t local = 0; local < 4U && first + 64U * local < rows; ++local) {
            const uint32_t r = first + 64U * local;
            auto row = bf[4U * h * local];
            DataCopy(value, valueCache[r * h], h);
            DataCopy(bf[16U * h], keyCache[r * 4U * h], h);
            SetFlag<HardEvent::MTE2_V>(load);
            for (uint32_t stream = 0U; stream < 4U; ++stream) {
                const auto ready = (stream & 1U) ? nextKey : load;
                const auto following = (stream & 1U) ? load : nextKey;
                const uint32_t active = 16U + 2U * (stream & 1U);
                auto key = bf[active * h];
                if (stream + 1U < 4U) {
                    DataCopy(bf[(16U + 2U * ((stream + 1U) & 1U)) * h], keyCache[(r * 4U + stream + 1U) * h], h);
                    SetFlag<HardEvent::MTE2_V>(following);
                }
                WaitFlag<HardEvent::MTE2_V>(ready);
                SourceGate(key, row[stream * h], gammaBf[stream * h], gammaBf[(4U + stream) * h],
                           stats, gate, h, epsilon);
                TailRow(value, row[stream * h], postF, gate, mse, key, h, epsilon);
                // The active Key also holds delta. Finish both reads before refilling it.
                SetFlag<HardEvent::V_MTE2>(gammaFree);
                WaitFlag<HardEvent::V_MTE2>(gammaFree);
            }
            SetFlag<HardEvent::V_MTE3>(store);
            WaitFlag<HardEvent::V_MTE3>(store);
            DataCopy(out[r * 4U * h], row, 4U * h);
        }
        // Each row has independent storage until the next group reuses all four.
        SetFlag<HardEvent::MTE3_MTE2>(outputFree);
        WaitFlag<HardEvent::MTE3_MTE2>(outputFree);
    }
    pipe.ReleaseEventID<HardEvent::MTE2_V>(nextKey);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(load);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(store);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(outputFree);
    pipe.ReleaseEventID<HardEvent::V_MTE2>(gammaFree);
}
#endif
} // namespace Fp8Panels
