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

namespace DynamicPanel {
using namespace AscendC;

#if defined(__DAV_VEC__)
// Two independent slots in the first 48 KiB of the future Key receive ring.
// Byte ranges: input0 [0,16K), out0 [16K,24K), input1 [24K,40K), out1 [40K,48K).
constexpr uint32_t kPpTile = 8192U;
constexpr uint32_t kPpSlotBytes = 3U * kPpTile;
static_assert(sizeof(fp8_e4m3fn_t) == 1 && sizeof(bfloat16_t) == 2);
static_assert(2U * kPpSlotBytes == 48U * 1024U);
constexpr Reg::CastTrait kPpBfToF32 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN
};
constexpr Reg::CastTrait kPpF32ToE4M3 = {
    Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT
};

__aicore__ inline void QuantizeFp8TileVf(
    LocalTensor<bfloat16_t> input, LocalTensor<fp8_e4m3fn_t> output, float scale, LocalTensor<float> maximum
)
{
    auto src = (__ubuf__ bfloat16_t*)input.GetPhyAddr();
    auto dst = (__ubuf__ fp8_e4m3fn_t*)output.GetPhyAddr();
    auto maxp = (__ubuf__ float*)maximum.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<bfloat16_t> bf;
        Reg::RegTensor<float> value, absValue, peak, globalMax;
        Reg::Duplicate(peak, 0.f, all);
        Reg::RegTensor<fp8_e4m3fn_t> quant;
        for (uint16_t i = 0; i < static_cast<uint16_t>(kPpTile / 64U); ++i) {
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(bf, src + i * 64U);
            Reg::Cast<float, bfloat16_t, kPpBfToF32>(value, bf, all);
            Reg::Muls(value, value, scale, all);
            // Test representability before conversion. Out-of-range tiles are
            // never consumed by an FP8 matmul, including the shared weight case.
            Reg::Abs(absValue, value, all);
            Reg::Max(peak, peak, absValue, all);
            Reg::Mins(value, value, 448.f, all);
            Reg::Maxs(value, value, -448.f, all);
            Reg::Cast<fp8_e4m3fn_t, float, kPpF32ToE4M3>(quant, value, all);
            Reg::StoreAlign<fp8_e4m3fn_t, Reg::StoreDist::DIST_PACK4_B32>(dst + i * 64U, quant, all);
        }
        Reg::ReduceMax(globalMax, peak, all);
        uint32_t n = 8;
        auto eight = Reg::UpdateMask<float>(n);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(maxp, globalMax, eight);
    }
}

// Each vector core quantizes its cyclic subset of the input tiles.
// The caller owns arenaBf and passes drained event IDs from the surrounding TPipe.
// A weight panel spans K rows. One DMA tile covers 32 rows of 256 columns.
template <typename EventT>
__aicore__ inline void QuantizeFp8InputsPingPong(
    LocalTensor<bfloat16_t> arenaBf, GlobalTensor<bfloat16_t> memory, GlobalTensor<bfloat16_t> keyWeights,
    GlobalTensor<fp8_e4m3fn_t> quantMemory, GlobalTensor<fp8_e4m3fn_t> quantWeights, uint64_t rows, uint32_t h,
    uint32_t activeAiv, uint32_t id, EventT load0, EventT load1, EventT store0, EventT store1, EventT toStore,
    EventT dmaScalar
)
{
    constexpr uint64_t tilesPerPanel = kMemoryWidth / 32U;
    constexpr uint64_t panelsPerStream = kHiddenSize / 256U;
    const uint64_t validMemory = rows * kMemoryWidth;
    const uint64_t memoryTiles = ((rows + 255ULL) / 256ULL) * tilesPerPanel;
    const uint64_t total = memoryTiles + 4ULL * panelsPerStream * tilesPerPanel;
    const uint64_t count = id < total ? 1ULL + (total - 1ULL - id) / activeAiv : 0ULL;
    auto arenaFp8 = arenaBf.ReinterpretCast<fp8_e4m3fn_t>();
    for (uint64_t i = 0; i <= count; ++i) {
        // Load task i while task i-1 computes. No slot is reused until its old store completes.
        if (i < count) {
            const uint32_t slot = static_cast<uint32_t>(i & 1ULL);
            const uint64_t tile = id + i * activeAiv;
            auto input = arenaBf[slot * (kPpSlotBytes / 2U)];
            if (i >= 2) {
                if (slot == 0)
                    WaitFlag<HardEvent::MTE3_MTE2>(store0);
                else
                    WaitFlag<HardEvent::MTE3_MTE2>(store1);
            }
            if (tile < memoryTiles) {
                const uint64_t base = tile * kPpTile;
                if (base < validMemory) {
                    const uint64_t left = validMemory - base;
                    const uint32_t valid = left >= kPpTile ? kPpTile : static_cast<uint32_t>(left);
                    DataCopy(input, memory[base], valid);
                }
            } else {
                // Quantized KN panels in [stream, H/256, K, 256].
                const uint64_t weightTile = tile - memoryTiles;
                const uint64_t panel = weightTile / tilesPerPanel;
                const uint64_t stream = panel / panelsPerStream;
                const uint64_t col = (panel % panelsPerStream) * 256U;
                const uint64_t row = (weightTile % tilesPerPanel) * 32U;
                const uint64_t src = (stream * kMemoryWidth + row) * h + col;
                DataCopyPad(
                    input, keyWeights[src], DataCopyExtParams{32, 512, static_cast<uint32_t>((h - 256) * 2), 0, 0},
                    {false, 0, 0, 0}
                );
            }
            if (slot == 0)
                SetFlag<HardEvent::MTE2_V>(load0);
            else
                SetFlag<HardEvent::MTE2_V>(load1);
        }
        if (i == 0)
            continue;
        const uint32_t slot = static_cast<uint32_t>((i - 1ULL) & 1ULL);
        const uint64_t tile = id + (i - 1ULL) * activeAiv;
        const bool isMemory = tile < memoryTiles;
        const uint64_t base = (isMemory ? tile : tile - memoryTiles) * kPpTile;
        auto input = arenaBf[slot * (kPpSlotBytes / 2U)];
        auto output = arenaFp8[slot * kPpSlotBytes + 2U * kPpTile];
        if (slot == 0)
            WaitFlag<HardEvent::MTE2_V>(load0);
        else
            WaitFlag<HardEvent::MTE2_V>(load1);
        if (isMemory && base + kPpTile > validMemory) {
            const uint32_t valid = base < validMemory ? static_cast<uint32_t>(validMemory - base) : 0U;
            Duplicate(input[valid], static_cast<bfloat16_t>(0.f), kPpTile - valid);
            PipeBarrier<PIPE_V>();
        }
        // At most 432 tiles per AIV. 432 * 32 B occupy bytes [49152,62976).
        auto maxima = arenaBf.ReinterpretCast<float>()[12288U + 8U * (i - 1ULL)];
        QuantizeFp8TileVf(input, output, isMemory ? 64.0f : 1024.0f, maxima);
        SetFlag<HardEvent::V_MTE3>(toStore);
        WaitFlag<HardEvent::V_MTE3>(toStore);
        if (isMemory)
            DataCopy(quantMemory[base], output, kPpTile);
        else
            DataCopy(quantWeights[base], output, kPpTile);
        if (slot == 0)
            SetFlag<HardEvent::MTE3_MTE2>(store0);
        else
            SetFlag<HardEvent::MTE3_MTE2>(store1);
    }
    if (count > 0)
        WaitFlag<HardEvent::MTE3_MTE2>(store0);
    if (count > 1)
        WaitFlag<HardEvent::MTE3_MTE2>(store1);
    SetFlag<HardEvent::MTE3_S>(dmaScalar);
    WaitFlag<HardEvent::MTE3_S>(dmaScalar);
    // Publish own[56] only after returning. Caller performs the cross-AIV handshake.
}
#endif
} // namespace DynamicPanel
