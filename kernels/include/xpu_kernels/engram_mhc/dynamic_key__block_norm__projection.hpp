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
#include "kernel_struct_fixpipe.h"
#include <xpu_kernels/engram_mhc/dynamic_key__block_norm__workspace_layout.hpp>
namespace DynamicPanel {
using namespace AscendC;
constexpr FixpipeConfig CubeToUb = {CO2Layout::ROW_MAJOR, true};
constexpr FixpipeConfig CubeToGm = {CO2Layout::ROW_MAJOR, false};
// aa[0:2] roll with B. aa[2:6] retain K tiles 0..3 for one group and phase.
// Both BF16 256x128 and FP8 256x256 occupy 64 KiB per A tile.
__aicore__ inline uint32_t L1ASlot(uint32_t step)
{
    return step < 4U ? step + 2U : (step & 1U);
}
// Key keeps A0..A3 resident at fixed slots 2..5.  The rolling A4..A14
// tiles follow the B phase so a panel's nonresident writes use the opposite
// physical half from the preceding panel when firstSlot flips.
__aicore__ inline uint32_t KeyASlot(uint32_t step, uint32_t firstSlot)
{
    return step < 4U ? step + 2U : ((step + firstSlot) & 1U);
}
// Zero-based Key panel, excluding the v Value panels. The returned offset
// is in FP8 elements from the start of all four [K, H] weight matrices.
__aicore__ inline uint64_t KeyPanelWeightOffset(uint32_t side, uint32_t keyPanel, uint32_t n, uint32_t j, uint32_t h)
{
    uint32_t nextStream = side, nextCol = keyPanel;
    if (keyPanel >= n) {
        uint32_t x = keyPanel - n;
        if (!side) {
            nextStream = x < n - j ? 2U : 3U;
            nextCol = x;
        } else if (x < j) {
            nextStream = 2U;
            nextCol = n - j + x;
        } else {
            nextStream = 3U;
            nextCol = x - j;
        }
    }
#if defined(ENGRAM_NATIVE_NK)
    return static_cast<uint64_t>(nextStream) * kMemoryWidth * h + static_cast<uint64_t>(nextCol) * 256 * kMemoryWidth;
#else
    return static_cast<uint64_t>(nextStream) * kMemoryWidth * h + static_cast<uint64_t>(nextCol) * 256U * kMemoryWidth;
#endif
}
__aicore__ inline void ComputeProjections(
    GM_ADDR memory, GM_ADDR keyWeights, GM_ADDR valueWeights, GM_ADDR sharedValue, GM_ADDR quantMemory,
    GM_ADDR quantWeights, GM_ADDR decisions, uint64_t rows, uint32_t h, uint32_t blocks
)
{
#if defined(__DAV_CUBE__)
    const uint32_t tileRows = TileRows(rows);
    const bool lowerHalf = tileRows == 256U;
    const uint32_t regions = tileRows / 64U;
    const uint32_t teamWidth = TeamWidth(rows);
    const uint32_t core = GetBlockIdx(), side = core % teamWidth, team = core / teamWidth, teams = blocks / teamWidth;
    TPipe pipe;
    auto inputFree = pipe.AllocEventID<HardEvent::M_MTE1>();
    auto upperFree = pipe.AllocEventID<HardEvent::M_MTE1>();
    TBuf<TPosition::VECCALC> mirror;
    pipe.InitBuffer(mirror, 65536);
    auto ub = mirror.Get<bfloat16_t>();
    TBuf<TPosition::A1> aa[6];
    TBuf<TPosition::B1> bb[2];
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> cc[4];
    // Physical L1 allocation order: two 256 KiB halves selected by address bit
    // 18, each with four 64 KiB slots: aa2,aa4,aa0,bb0 | aa3,aa5,aa1,bb1.
    for (uint32_t s = 0; s < 2; ++s) {
        pipe.InitBuffer(aa[2 + s], 65536);
        pipe.InitBuffer(aa[4 + s], 65536);
        pipe.InitBuffer(aa[s], 65536);
        pipe.InitBuffer(bb[s], 65536);
    }
    pipe.InitBuffer(a2, 65536);
    pipe.InitBuffer(b2, 65536);
    for (uint32_t q = 0; q < regions; ++q)
        pipe.InitBuffer(cc[q], 65536);
    LocalTensor<bfloat16_t> al1[6];
    LocalTensor<bfloat16_t> bl1[2] = {bb[0].Get<bfloat16_t>(), bb[1].Get<bfloat16_t>()};
    LocalTensor<fp8_e4m3fn_t> al1Fp8[6];
    for (uint32_t s = 0; s < 6; ++s) {
        al1[s] = aa[s].Get<bfloat16_t>();
        al1Fp8[s] = aa[s].Get<fp8_e4m3fn_t>();
    }
    LocalTensor<fp8_e4m3fn_t> bl1Fp8[2] = {bb[0].Get<fp8_e4m3fn_t>(), bb[1].Get<fp8_e4m3fn_t>()};
    auto al0 = a2.Get<bfloat16_t>();
    auto bl0 = b2.Get<bfloat16_t>();
    auto al0Fp8 = a2.Get<fp8_e4m3fn_t>();
    auto bl0Fp8 = b2.Get<fp8_e4m3fn_t>();
    LocalTensor<float> c[4];
    for (uint32_t q = 0; q < regions; ++q) {
        c[q] = cc[q].Get<float>();
        SetFlag<HardEvent::FIX_M>(q);
    }
    GlobalTensor<bfloat16_t> ag, kg, vg, out;
    GlobalTensor<fp8_e4m3fn_t> agFp8, kgFp8;
    ag.SetGlobalBuffer((__gm__ bfloat16_t*)memory);
    kg.SetGlobalBuffer((__gm__ bfloat16_t*)keyWeights);
    vg.SetGlobalBuffer((__gm__ bfloat16_t*)valueWeights);
    out.SetGlobalBuffer((__gm__ bfloat16_t*)sharedValue);
    agFp8.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)quantMemory);
    kgFp8.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)quantWeights);
    LoadData2DParamsV2 la{}, lb{};
    la.mStep = 8;
    la.kStep = 8;
    la.srcStride = tileRows / 16U;
    la.dstStride = 8;
    la.ifTranspose = false;
    LoadData2DParamsV2 laFp8{}, lbFp8{};
#if defined(ENGRAM_NATIVE_NK)
    lb.mStep = 8;
    lb.kStep = 8;
    lb.srcStride = 16;
    lb.dstStride = 8;
    lb.ifTranspose = false;
    constexpr uint32_t bOffset = 2048, fOffset = 4096;
#else
    constexpr uint32_t bOffset = 16384, fOffset = 32768;
    lb.mStep = 8;
    lb.kStep = 8;
    lb.srcStride = 8;
    lb.dstStride = 8;
    lb.ifTranspose = true;
#endif
    // C310 FP8 uses 32-element NZ blocks.  The L1 source tiles are full
    // M128 or M256 with N256/K256 matrices; each L0 load consumes one 128-row/128-column
    // quadrant.  A's source stride is therefore 8 or 16 x 512B for the full K256
    // row block, while its destination stride remains the 128-row value 8.
    laFp8.mStep = 8;
    laFp8.kStep = 8;
    laFp8.srcStride = tileRows / 16U;
    laFp8.dstStride = 8;
    laFp8.ifTranspose = false;
    // For B's transposed 128-column quadrant, the recovered C310 helper gives
    // mStep=ceil(K256/16)=16, kStep=ceil(N128/32)=4,
    // srcStride=K256*32/512=16 source blocks, dstStride=N128/16=8.
#if defined(ENGRAM_NATIVE_NK)
    lbFp8.mStep = 8;
    lbFp8.kStep = 8;
    lbFp8.srcStride = 16;
    lbFp8.dstStride = 8;
    lbFp8.ifTranspose = false;
#else
    lbFp8.mStep = 16;
    lbFp8.kStep = 4;
    lbFp8.srcStride = 16;
    lbFp8.dstStride = 8;
    lbFp8.ifTranspose = true;
#endif
    constexpr uint32_t call = 1U;
    const uint32_t n = h / 256, v = n / teamWidth + (side < n % teamWidth ? 1U : 0U), j = KeySplitJ(h),
                   keyPanels = 4 * n / teamWidth;
    const uint32_t valueSteps = kMemoryWidth / 128U, keySteps = kMemoryWidth / 256U;
    for (uint64_t group = team; group * tileRows < rows; group += teams) {
        uint64_t row0 = group * tileRows;
        uint32_t keyIndex = 0;
        bool useFp8 = false;
        for (uint32_t panel = 0; panel < v + keyPanels; ++panel) {
            if (panel == v) {
                // Value may overlap AIV online quantisation.  Do not consume a Key
                // panel until both paired AIVs have published their local mode-4 ready.
                // The following Key MTE2 reads depend on online FP8 GM quantisation;
                // wait on the consumer pipeline, not only on the later Fixpipe stage.
                CrossCoreWaitFlag<4, PIPE_MTE2>(6);
                CrossCoreWaitFlag<4, PIPE_MTE2>(22);
                // This AIC and its two vector lanes agree on a single mode per 256 rows.
                SetFlag<HardEvent::MTE2_S>(0);
                WaitFlag<HardEvent::MTE2_S>(0);
                auto answer = (__gm__ volatile uint32_t*)decisions + 2U * core * EngramWorkspace::kControlWords;
                const uint32_t expected = (call << 16) | static_cast<uint32_t>(group + 1);
                uint32_t code = 0U;
                for (uint32_t i = 0; i < 2000000U; ++i) {
                    dcci((__gm__ uint64_t*)answer, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
                    if (answer[0] == expected) {
                        code = answer[1];
                        if (code == 1U || code == 2U)
                            break;
                    }
                }
                if (code != 1U && code != 2U)
                    ascendc_assert(false, "Key precision timeout, core=%u epoch=%u", core, expected);
                useFp8 = (code == 2U);
            }
            int stream = -1;
            uint32_t col = (side * (n / teamWidth) + (side < n % teamWidth ? side : n % teamWidth) + panel) * 256;
            if (panel >= v && panel < v + n) {
                stream = side;
                col = (panel - v) * 256;
            }
            if (panel >= v + n) {
                uint32_t x = panel - v - n;
                if (!side) {
                    stream = x < n - j ? 2 : 3;
                    col = x * 256;
                } else if (x < j) {
                    stream = 2;
                    col = (n - j + x) * 256;
                } else {
                    stream = 3;
                    col = (x - j) * 256;
                }
            }
            GlobalTensor<bfloat16_t> wg;
            wg.SetGlobalBuffer(
                stream < 0 ? (__gm__ bfloat16_t*)valueWeights
                           : (__gm__ bfloat16_t*)keyWeights + static_cast<uint64_t>(stream) * kMemoryWidth * h
            );
            if (stream < 0 || !useFp8) {
                // Fill each resident slice on its first use. B always runs on the original
                // two-slot chain, so a hit still waits for this panel's B to arrive.
                if (panel == 0)
                    DataCopy(
                        al1[L1ASlot(0)], ag[row0 * kMemoryWidth],
                        Nd2NzParams{
                            1, static_cast<uint16_t>(tileRows), 128, 0, kMemoryWidth, static_cast<uint16_t>(tileRows),
                            1, 0
                        }
                    );
#if defined(ENGRAM_NATIVE_NK)
                DataCopy(
                    bl1[0], wg[static_cast<uint64_t>(col) * kMemoryWidth],
                    Nd2NzParams{1, 256, 128, 0, kMemoryWidth, 256, 1, 0}
                );
#else
                DataCopy(bl1[0], wg[col], Nd2NzParams{1, 128, 256, 0, (uint64_t)h, 128, 1, 0});
#endif
                SetFlag<HardEvent::MTE2_MTE1>(0);
                if (panel == 0)
                    DataCopy(
                        al1[L1ASlot(1)], ag[row0 * kMemoryWidth + 128],
                        Nd2NzParams{
                            1, static_cast<uint16_t>(tileRows), 128, 0, kMemoryWidth, static_cast<uint16_t>(tileRows),
                            1, 0
                        }
                    );
#if defined(ENGRAM_NATIVE_NK)
                DataCopy(
                    bl1[1], wg[static_cast<uint64_t>(128) + static_cast<uint64_t>(col) * kMemoryWidth],
                    Nd2NzParams{1, 256, 128, 0, kMemoryWidth, 256, 1, 0}
                );
#else
                DataCopy(
                    bl1[1], wg[static_cast<uint64_t>(128) * h + col],
                    Nd2NzParams{1, 128, 256, 0, (uint64_t)h, 128, 1, 0}
                );
#endif
                SetFlag<HardEvent::MTE2_MTE1>(1);
                WaitFlag<HardEvent::MTE2_MTE1>(0);
                LoadData(al0, al1[L1ASlot(0)], la);
                LoadData(bl0, bl1[0], lb);
                SetFlag<HardEvent::MTE1_M>(0);
                if (lowerHalf) {
                    LoadData(al0[16384], al1[L1ASlot(0)][128 * 16], la);
                }
                LoadData(bl0[16384], bl1[0][bOffset], lb);
                SetFlag<HardEvent::MTE1_M>(1);
                SetFlag<HardEvent::MTE1_MTE2>(0);
                for (uint32_t step = 0; step < valueSteps; ++step) {
                    uint32_t slot = step % 2;
                    // A0/B0 were prepared after the previous q2. The other halves wait only q3.
                    if (step) {
                        WaitFlag<HardEvent::M_MTE1>(upperFree);
                        if (lowerHalf) {
                            LoadData(al0[16384], al1[L1ASlot(step)][128 * 16], la);
                        }
                        LoadData(bl0[16384], bl1[slot][bOffset], lb);
                        SetFlag<HardEvent::MTE1_M>(1);
                        SetFlag<HardEvent::MTE1_MTE2>(slot);
                    }
                    if (step + 2 < valueSteps) {
                        WaitFlag<HardEvent::MTE1_MTE2>(slot);
                        if (step + 2 >= 4U || panel == 0)
                            DataCopy(
                                al1[L1ASlot(step + 2)], ag[row0 * kMemoryWidth + (step + 2) * 128],
                                Nd2NzParams{
                                    1, static_cast<uint16_t>(tileRows), 128, 0, kMemoryWidth,
                                    static_cast<uint16_t>(tileRows), 1, 0
                                }
                            );
#if defined(ENGRAM_NATIVE_NK)
                        DataCopy(
                            bl1[slot],
                            wg[static_cast<uint64_t>((step + 2) * 128) + static_cast<uint64_t>(col) * kMemoryWidth],
                            Nd2NzParams{1, 256, 128, 0, kMemoryWidth, 256, 1, 0}
                        );
#else
                        DataCopy(
                            bl1[slot], wg[static_cast<uint64_t>((step + 2) * 128) * h + col],
                            Nd2NzParams{1, 128, 256, 0, (uint64_t)h, 128, 1, 0}
                        );
#endif
                        SetFlag<HardEvent::MTE2_MTE1>(slot);
                    }
                    WaitFlag<HardEvent::MTE1_M>(0);
                    if (!step)
                        WaitFlag<HardEvent::FIX_M>(0);
                    Mmad(c[0], al0, bl0, MmadParams(128, 128, 128, 0, false, step == 0));
                    if (step + 1 == valueSteps)
                        SetFlag<HardEvent::M_FIX>(0);
                    WaitFlag<HardEvent::MTE1_M>(1);
                    if (!step)
                        WaitFlag<HardEvent::FIX_M>(1);
                    Mmad(c[1], al0, bl0[16384], MmadParams(128, 128, 128, 0, false, step == 0));
                    if (step + 1 == valueSteps)
                        SetFlag<HardEvent::M_FIX>(1);
                    if (lowerHalf) {
                        if (!step)
                            WaitFlag<HardEvent::FIX_M>(2);
                        Mmad(c[2], al0[16384], bl0, MmadParams(128, 128, 128, 0, false, step == 0));
                        if (step + 1 == valueSteps)
                            SetFlag<HardEvent::M_FIX>(2);
                    }
                    if (step + 1 < valueSteps) {
                        SetFlag<HardEvent::M_MTE1>(inputFree);
                        WaitFlag<HardEvent::M_MTE1>(inputFree);
                        WaitFlag<HardEvent::MTE2_MTE1>(slot ^ 1);
                        LoadData(al0, al1[L1ASlot(step + 1)], la);
                        LoadData(bl0, bl1[slot ^ 1], lb);
                        SetFlag<HardEvent::MTE1_M>(0);
                    }
                    if (lowerHalf) {
                        if (!step)
                            WaitFlag<HardEvent::FIX_M>(3);
                        Mmad(c[3], al0[16384], bl0[16384], MmadParams(128, 128, 128, 0, false, step == 0));
                        if (step + 1 == valueSteps)
                            SetFlag<HardEvent::M_FIX>(3);
                    }
                    SetFlag<HardEvent::M_MTE1>(upperFree);
                }
                // Complete the last q3 read before the next panel primes either L0 half.
                WaitFlag<HardEvent::M_MTE1>(upperFree);
                WaitFlag<HardEvent::MTE1_MTE2>(0);
                WaitFlag<HardEvent::MTE1_MTE2>(1);
            } else {
                GlobalTensor<fp8_e4m3fn_t> wgFp8;
                wgFp8.SetGlobalBuffer(
                    (__gm__ fp8_e4m3fn_t*)quantWeights + static_cast<uint64_t>(stream) * kMemoryWidth * h
                );
                // Treat the Key B sequence as one continuous two-slot stream. A retains
                // its own per-panel map because the first four A tiles are resident.
                const uint32_t keyPanel = panel - v, firstSlot = (keyPanel * keySteps) & 1U;
                const bool hasNext = keyPanel + 1U < keyPanels;
                const uint64_t nextBase = hasNext ? KeyPanelWeightOffset(side, keyPanel + 1U, n, j, h) : 0ULL;
                if (panel == v) {
                    DataCopy(
                        al1Fp8[KeyASlot(0, firstSlot)], agFp8[row0 * kMemoryWidth],
                        Nd2NzParams{
                            1, static_cast<uint16_t>(tileRows), 256, 0, kMemoryWidth, static_cast<uint16_t>(tileRows),
                            1, 0
                        }
                    );
#if defined(ENGRAM_NATIVE_NK)
                    DataCopy(
                        bl1Fp8[0], wgFp8[static_cast<uint64_t>(col) * kMemoryWidth],
                        Nd2NzParams{1, 256, 256, 0, kMemoryWidth, 256, 1, 0}
                    );
#else
                    DataCopy(
                        bl1Fp8[0], wgFp8[static_cast<uint64_t>(col) * kMemoryWidth],
                        Nd2NzParams{1, 256, 256, 0, 256, 256, 1, 0}
                    );
#endif
                    SetFlag<HardEvent::MTE2_MTE1>(0);
                    DataCopy(
                        al1Fp8[KeyASlot(1, firstSlot)], agFp8[row0 * kMemoryWidth + 256],
                        Nd2NzParams{
                            1, static_cast<uint16_t>(tileRows), 256, 0, kMemoryWidth, static_cast<uint16_t>(tileRows),
                            1, 0
                        }
                    );
#if defined(ENGRAM_NATIVE_NK)
                    DataCopy(
                        bl1Fp8[1], wgFp8[static_cast<uint64_t>(256) + static_cast<uint64_t>(col) * kMemoryWidth],
                        Nd2NzParams{1, 256, 256, 0, kMemoryWidth, 256, 1, 0}
                    );
#else
                    DataCopy(
                        bl1Fp8[1], wgFp8[65536ULL + static_cast<uint64_t>(col) * kMemoryWidth],
                        Nd2NzParams{1, 256, 256, 0, 256, 256, 1, 0}
                    );
#endif
                    SetFlag<HardEvent::MTE2_MTE1>(1);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(firstSlot);
                LoadData(al0Fp8, al1Fp8[KeyASlot(0, firstSlot)], laFp8);
                LoadData(bl0Fp8, bl1Fp8[firstSlot], lbFp8);
                SetFlag<HardEvent::MTE1_M>(0);
                if (lowerHalf) {
                    LoadData(al0Fp8[32768], al1Fp8[KeyASlot(0, firstSlot)][128 * 32], laFp8);
                }
                LoadData(bl0Fp8[32768], bl1Fp8[firstSlot][fOffset], lbFp8);
                SetFlag<HardEvent::MTE1_M>(1);
                SetFlag<HardEvent::MTE1_MTE2>(firstSlot);
                for (uint32_t step = 0; step < keySteps; ++step) {
                    uint32_t slot = (step + firstSlot) & 1U;
                    // A0/B0 were prepared after the previous q2. The other halves wait only q3.
                    if (step) {
                        WaitFlag<HardEvent::M_MTE1>(upperFree);
                        if (lowerHalf) {
                            LoadData(al0Fp8[32768], al1Fp8[KeyASlot(step, firstSlot)][128 * 32], laFp8);
                        }
                        LoadData(bl0Fp8[32768], bl1Fp8[slot][fOffset], lbFp8);
                        SetFlag<HardEvent::MTE1_M>(1);
                        SetFlag<HardEvent::MTE1_MTE2>(slot);
                    }
                    if (step + 2 < keySteps) {
                        WaitFlag<HardEvent::MTE1_MTE2>(slot);
                        if (step + 2 >= 4U || panel == v)
                            DataCopy(
                                al1Fp8[KeyASlot(step + 2, firstSlot)], agFp8[row0 * kMemoryWidth + (step + 2) * 256],
                                Nd2NzParams{
                                    1, static_cast<uint16_t>(tileRows), 256, 0, kMemoryWidth,
                                    static_cast<uint16_t>(tileRows), 1, 0
                                }
                            );
#if defined(ENGRAM_NATIVE_NK)
                        DataCopy(
                            bl1Fp8[slot],
                            wgFp8[static_cast<uint64_t>((step + 2) * 256) + static_cast<uint64_t>(col) * kMemoryWidth],
                            Nd2NzParams{1, 256, 256, 0, kMemoryWidth, 256, 1, 0}
                        );
#else
                        DataCopy(
                            bl1Fp8[slot], wgFp8[(step + 2) * 65536ULL + static_cast<uint64_t>(col) * kMemoryWidth],
                            Nd2NzParams{1, 256, 256, 0, 256, 256, 1, 0}
                        );
#endif
                        SetFlag<HardEvent::MTE2_MTE1>(slot);
                    } else if (hasNext) {
                        // The final high-half reads of k=22,23 release next B0,B1 in order.
                        // Keep the new ready flags live until the next panel consumes them.
                        WaitFlag<HardEvent::MTE1_MTE2>(slot);
#if defined(ENGRAM_NATIVE_NK)
                        const uint64_t src = nextBase + static_cast<uint64_t>(step - (keySteps - 2U)) * 256U;
                        DataCopy(bl1Fp8[slot], kgFp8[src], Nd2NzParams{1, 256, 256, 0, kMemoryWidth, 256, 1, 0});
#else
                        const uint64_t src = nextBase + static_cast<uint64_t>(step - (keySteps - 2U)) * 65536ULL;
                        DataCopy(bl1Fp8[slot], kgFp8[src], Nd2NzParams{1, 256, 256, 0, 256, 256, 1, 0});
#endif
                        SetFlag<HardEvent::MTE2_MTE1>(slot);
                    }
                    WaitFlag<HardEvent::MTE1_M>(0);
                    if (!step)
                        WaitFlag<HardEvent::FIX_M>(0);
                    Mmad(c[0], al0Fp8, bl0Fp8, MmadParams(128, 128, 256, 0, false, step == 0));
                    if (step + 1 == keySteps)
                        SetFlag<HardEvent::M_FIX>(0);
                    WaitFlag<HardEvent::MTE1_M>(1);
                    if (!step)
                        WaitFlag<HardEvent::FIX_M>(1);
                    Mmad(c[1], al0Fp8, bl0Fp8[32768], MmadParams(128, 128, 256, 0, false, step == 0));
                    if (step + 1 == keySteps)
                        SetFlag<HardEvent::M_FIX>(1);
                    if (lowerHalf) {
                        if (!step)
                            WaitFlag<HardEvent::FIX_M>(2);
                        Mmad(c[2], al0Fp8[32768], bl0Fp8, MmadParams(128, 128, 256, 0, false, step == 0));
                        if (step + 1 == keySteps)
                            SetFlag<HardEvent::M_FIX>(2);
                    }
                    if (step + 1 < keySteps) {
                        SetFlag<HardEvent::M_MTE1>(inputFree);
                        WaitFlag<HardEvent::M_MTE1>(inputFree);
                        WaitFlag<HardEvent::MTE2_MTE1>(slot ^ 1);
                        LoadData(al0Fp8, al1Fp8[KeyASlot(step + 1, firstSlot)], laFp8);
                        LoadData(bl0Fp8, bl1Fp8[slot ^ 1], lbFp8);
                        SetFlag<HardEvent::MTE1_M>(0);
                    }
                    if (lowerHalf) {
                        if (!step)
                            WaitFlag<HardEvent::FIX_M>(3);
                        Mmad(c[3], al0Fp8[32768], bl0Fp8[32768], MmadParams(128, 128, 256, 0, false, step == 0));
                        if (step + 1 == keySteps)
                            SetFlag<HardEvent::M_FIX>(3);
                    }
                    SetFlag<HardEvent::M_MTE1>(upperFree);
                }
                // Complete the last q3 read before the next panel primes either L0 half.
                WaitFlag<HardEvent::M_MTE1>(upperFree);
                if (!hasNext) {
                    WaitFlag<HardEvent::MTE1_MTE2>(0);
                    WaitFlag<HardEvent::MTE1_MTE2>(1);
                }
            }
            for (uint32_t q = 0; q < regions; ++q) {
                WaitFlag<HardEvent::M_FIX>(q);
                if (stream < 0) {
                    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
                    p.nSize = 128;
                    p.mSize = 128;
                    p.srcStride = 128;
                    p.dstStride = h;
                    p.quantPre = QuantMode_t::F322BF16;
                    Fixpipe<bfloat16_t, float, CubeToGm>(
                        out[(row0 + (q / 2) * 128) * h + col + (q % 2) * 128], c[q], p
                    );
                } else {
                    for (uint32_t part = 0; part < 4; ++part) {
                        uint32_t lane = part % 2, stripe = (q / 2) * 2 + part / 2;
                        if (keyIndex && q % 2 == 0)
                            CrossCoreWaitFlag<4, PIPE_FIX>(8 + stripe + lane * 16);
                        FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
                        p.nSize = 128;
                        p.mSize = 32;
                        p.srcStride = 128;
                        p.dstStride = 256;
                        p.quantPre = QuantMode_t::F322BF16;
                        p.dualDstCtl = 0;
                        p.subBlockId = lane;
                        Fixpipe<bfloat16_t, float, CubeToUb>(
                            ub[stripe * 8192 + (q % 2) * 128], c[q][part * 32 * 16], p
                        );
                        if (q % 2)
                            CrossCoreSetFlag<4, PIPE_FIX>(stripe + lane * 16);
                    }
                }
                SetFlag<HardEvent::FIX_M>(q);
            }
            if (stream >= 0)
                ++keyIndex;
            if (panel + 1 == v) {
                CrossCoreSetFlag<4, PIPE_FIX>(4);
                CrossCoreSetFlag<4, PIPE_FIX>(20);
            }
        }
        for (uint32_t stripe = 0; stripe < regions; ++stripe) {
            CrossCoreWaitFlag<4, PIPE_FIX>(8 + stripe);
            CrossCoreWaitFlag<4, PIPE_FIX>(24 + stripe);
        }
        CrossCoreWaitFlag<4, PIPE_FIX>(5);
        CrossCoreWaitFlag<4, PIPE_FIX>(21);
    }
    for (uint32_t q = 0; q < regions; ++q)
        WaitFlag<HardEvent::FIX_M>(q);
    __asm__ __volatile__("" ::: "memory");
    pipe.ReleaseEventID<HardEvent::M_MTE1>(inputFree);
    pipe.ReleaseEventID<HardEvent::M_MTE1>(upperFree);
#endif
}
} // namespace DynamicPanel
