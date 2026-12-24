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
#include <xpu_kernels/engram_mhc/fp8__waves__workspace_layout.hpp>
namespace Fp8Waves {
using namespace AscendC;
constexpr FixpipeConfig CubeToUb = {CO2Layout::ROW_MAJOR, true};
constexpr FixpipeConfig CubeToGm = {CO2Layout::ROW_MAJOR, false};
// aa[0:3] roll with B. aa[3:5] retain K tiles 0..1 for one group and phase.
// Both BF16 256x128 and FP8 256x256 occupy 64 KiB per A tile.
__aicore__ inline uint32_t L1ASlot(uint32_t step)
{
    return step < 2U ? step + 3U : step % 3U;
}
// Key keeps A0..A3 resident at fixed slots 2..5.  The rolling A4..A14
// tiles follow the B phase so a panel's nonresident writes use the opposite
// physical half from the preceding panel when firstSlot flips.
__aicore__ inline uint32_t KeyASlot(uint32_t step, uint32_t firstSlot)
{
    return step < 2U ? step + 3U : step % 3U;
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
    return static_cast<uint64_t>(nextStream) * kMemoryWidth * h + static_cast<uint64_t>(nextCol) * 256U * kMemoryWidth;
}
__aicore__ inline void ComputeProjections(
    GM_ADDR sharedValue, GM_ADDR memoryFP8, GM_ADDR keyFP8, GM_ADDR valueFP8, uint64_t rows, uint32_t h, uint32_t blocks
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
    TBuf<TPosition::A1> aa[5];
    TBuf<TPosition::B1> bb[3];
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> cc[4];
    // Two fixed A tiles and three rotating pairs.
    for (uint32_t s = 0; s < 5; ++s)
        pipe.InitBuffer(aa[s], 65536);
    for (uint32_t s = 0; s < 3; ++s)
        pipe.InitBuffer(bb[s], 65536);
    pipe.InitBuffer(a2, 65536);
    pipe.InitBuffer(b2, 65536);
    for (uint32_t q = 0; q < regions; ++q)
        pipe.InitBuffer(cc[q], 65536);
    LocalTensor<bfloat16_t> al1[5];
    LocalTensor<bfloat16_t> bl1[3] = {bb[0].Get<bfloat16_t>(), bb[1].Get<bfloat16_t>(), bb[2].Get<bfloat16_t>()};
    LocalTensor<fp8_e4m3fn_t> al1Fp8[5];
    for (uint32_t s = 0; s < 5; ++s) {
        al1[s] = aa[s].Get<bfloat16_t>();
        al1Fp8[s] = aa[s].Get<fp8_e4m3fn_t>();
    }
    LocalTensor<fp8_e4m3fn_t> bl1Fp8[3] = {
        bb[0].Get<fp8_e4m3fn_t>(), bb[1].Get<fp8_e4m3fn_t>(), bb[2].Get<fp8_e4m3fn_t>()
    };
    auto al0 = a2.Get<bfloat16_t>();
    auto bl0 = b2.Get<bfloat16_t>();
    auto al0Fp8 = a2.Get<fp8_e4m3fn_t>();
    auto bl0Fp8 = b2.Get<fp8_e4m3fn_t>();
    LocalTensor<float> c[4];
    for (uint32_t q = 0; q < regions; ++q) {
        c[q] = cc[q].Get<float>();
        SetFlag<HardEvent::FIX_M>(q);
    }
    GlobalTensor<bfloat16_t> out;
    GlobalTensor<fp8_e4m3fn_t> agFp8, kgFp8;
    out.SetGlobalBuffer((__gm__ bfloat16_t*)sharedValue);
    agFp8.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)memoryFP8);
    kgFp8.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)keyFP8);
    LoadData2DParamsV2 la{}, lb{};
    la.mStep = 8;
    la.kStep = 8;
    la.srcStride = tileRows / 16U;
    la.dstStride = 8;
    la.ifTranspose = false;
    LoadData2DParamsV2 laFp8{}, lbFp8{};
    constexpr uint32_t bOffset = 16384, fOffset = 32768;
    lb.mStep = 8;
    lb.kStep = 8;
    lb.srcStride = 8;
    lb.dstStride = 8;
    lb.ifTranspose = true;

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
    lbFp8.mStep = 16;
    lbFp8.kStep = 4;
    lbFp8.srcStride = 16;
    lbFp8.dstStride = 8;
    lbFp8.ifTranspose = true;

    const uint32_t keySteps = kMemoryWidth / 256U;
    for (uint64_t start = 0; start * tileRows < rows;) {
        const uint32_t teamWidth = ActiveOwners(rows, start);
        const uint32_t team = core / teamWidth, side = core % teamWidth;
        const uint64_t group = start + team;
        start += blocks / teamWidth;
        const uint32_t n = h / 256;
        // An eight-AIC group is split into four pairs.  The two members of a pair
        // share one Key stream and divide its 28 panels into 14+14, while their
        // Value panels are 4+3.  Width two and four keep the mixedlast mapping.
        const uint32_t v = teamWidth == 8U ? 4U - (side & 1U) : n / teamWidth;
        const uint32_t j = KeySplitJ(h), keyPanels = 4 * n / teamWidth;
        uint64_t row0 = group * tileRows;
        uint32_t keyIndex = 0;
        for (uint32_t panel = 0; panel < v + keyPanels; ++panel) {
            int stream = -1;
            uint32_t col = 0;
            if (teamWidth == 8U) {
                const uint32_t pair = side >> 1U, sub = side & 1U;
                const uint32_t valueStart = pair * 7U + sub * 4U;
                if (panel < v) {
                    col = (valueStart + panel) * 256U;
                } else {
                    stream = static_cast<int>(pair);
                    col = (sub * 14U + panel - v) * 256U;
                }
            } else {
                col = (side * v + panel) * 256U;
                if (panel >= v && panel < v + n) {
                    stream = side;
                    col = (panel - v) * 256U;
                }
                if (panel >= v + n) {
                    uint32_t x = panel - v - n;
                    if (!side) {
                        stream = x < n - j ? 2 : 3;
                        col = x * 256U;
                    } else if (x < j) {
                        stream = 2;
                        col = (n - j + x) * 256U;
                    } else {
                        stream = 3;
                        col = (x - j) * 256U;
                    }
                }
            }
            {
                GlobalTensor<fp8_e4m3fn_t> wgFp8;
                if (stream < 0) {
                    wgFp8.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)valueFP8);
                } else {
                    wgFp8.SetGlobalBuffer(
                        (__gm__ fp8_e4m3fn_t*)keyFP8 + static_cast<uint64_t>(stream) * kMemoryWidth * h
                    );
                }
                // One chain for Value and Key0..3. Keep the first 2 K tiles of A in L1.
                const uint32_t firstSlot = (panel * keySteps) & 1U;
                const bool hasNext = panel + 1U < v + keyPanels;
                // Value and Key are separate input allocations. For another Value
                // panel, advance the current Value pointer by one column tile.
                const bool nextIsValue = panel + 1U < v;
                const uint64_t nextBase =
                    nextIsValue
                        ? static_cast<uint64_t>(col + 256U) * kMemoryWidth
                        : (hasNext ? (teamWidth == 8U ? (static_cast<uint64_t>(side >> 1U) * kMemoryWidth * h +
                                                         static_cast<uint64_t>((side & 1U) * 14U + panel + 1U - v) *
                                                             256U * kMemoryWidth)
                                                      : KeyPanelWeightOffset(side, panel + 1U - v, n, j, h))
                                   : 0ULL);
                if (panel == 0U) {
                    DataCopy(al1Fp8[KeyASlot(0, firstSlot)], agFp8[row0 * kMemoryWidth], tileRows * 256U);
                    DataCopy(bl1Fp8[0], wgFp8[static_cast<uint64_t>(col) * kMemoryWidth], 65536U);

                    SetFlag<HardEvent::MTE2_MTE1>(0);
                    DataCopy(
                        al1Fp8[KeyASlot(1, firstSlot)], agFp8[row0 * kMemoryWidth + tileRows * 256U], tileRows * 256U
                    );
                    DataCopy(bl1Fp8[1], wgFp8[65536ULL + static_cast<uint64_t>(col) * kMemoryWidth], 65536U);

                    SetFlag<HardEvent::MTE2_MTE1>(1);
                    DataCopy(al1Fp8[2], agFp8[row0 * kMemoryWidth + tileRows * 512U], tileRows * 256U);
                    DataCopy(bl1Fp8[2], wgFp8[131072ULL + static_cast<uint64_t>(col) * kMemoryWidth], 65536U);
                    SetFlag<HardEvent::MTE2_MTE1>(2);
                }
                if (!panel) {
                    WaitFlag<HardEvent::MTE2_MTE1>(firstSlot);
                    LoadData(al0Fp8, al1Fp8[KeyASlot(0, firstSlot)], laFp8);
                    LoadData(bl0Fp8, bl1Fp8[firstSlot], lbFp8);
                    SetFlag<HardEvent::MTE1_M>(0);
                }
                if (lowerHalf) {
                    LoadData(al0Fp8[32768], al1Fp8[KeyASlot(0, firstSlot)][128 * 32], laFp8);
                }
                LoadData(bl0Fp8[32768], bl1Fp8[firstSlot][fOffset], lbFp8);
                SetFlag<HardEvent::MTE1_M>(1);
                SetFlag<HardEvent::MTE1_MTE2>(firstSlot);
                for (uint32_t step = 0; step < keySteps; ++step) {
                    uint32_t slot = step % 3U;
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
                    if (step + 3 < keySteps) {
                        WaitFlag<HardEvent::MTE1_MTE2>(slot);

                        DataCopy(
                            al1Fp8[KeyASlot(step + 3, firstSlot)],
                            agFp8[row0 * kMemoryWidth + (step + 3) * tileRows * 256U], tileRows * 256U
                        );
                        DataCopy(
                            bl1Fp8[slot], wgFp8[(step + 3) * 65536ULL + static_cast<uint64_t>(col) * kMemoryWidth],
                            65536U
                        );

                        SetFlag<HardEvent::MTE2_MTE1>(slot);
                    } else if (hasNext) {
                        // The final high-half reads of k=22,23 release next B0,B1 in order.
                        // Keep the new ready flags live until the next panel consumes them.
                        WaitFlag<HardEvent::MTE1_MTE2>(slot);
                        if (slot == 2U)
                            DataCopy(al1Fp8[2], agFp8[row0 * kMemoryWidth + tileRows * 512U], tileRows * 256U);
                        const uint64_t src = nextBase + static_cast<uint64_t>(step - (keySteps - 3U)) * 65536ULL;
                        if (nextIsValue) {
                            DataCopy(bl1Fp8[slot], wgFp8[src], 65536U);
                        } else {
                            DataCopy(bl1Fp8[slot], kgFp8[src], 65536U);
                        }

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
                    // After C10 consumes B0 the low half can carry the next panel.
                    if (step + 1 < keySteps || hasNext) {
                        SetFlag<HardEvent::M_MTE1>(inputFree);
                        WaitFlag<HardEvent::M_MTE1>(inputFree);
                        WaitFlag<HardEvent::MTE2_MTE1>((slot + 1) % 3);
                        LoadData(al0Fp8, al1Fp8[KeyASlot(step + 1 == keySteps ? 0U : step + 1, firstSlot)], laFp8);
                        LoadData(bl0Fp8, bl1Fp8[(slot + 1) % 3], lbFp8);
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
                    WaitFlag<HardEvent::MTE1_MTE2>(2);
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
} // namespace Fp8Waves
