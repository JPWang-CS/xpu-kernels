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
#include <xpu_kernels/engram_mhc/common__residual_front.hpp>
#include <xpu_kernels/engram_mhc/dynamic_key__block_norm__workspace_layout.hpp>
#include <xpu_kernels/engram_mhc/common__vector_primitives.hpp>
#include <xpu_kernels/engram_mhc/dynamic_key__block_norm__quantize_tiles.hpp>
namespace DynamicPanel {
using namespace AscendC;
using BF = bfloat16_t;
constexpr uint32_t RingBytes = 65536, SlotElements = 8192, ArenaBytes = 253952;
constexpr auto Up = engram_onchip::kCastB16ToB32;
constexpr auto Down = engram_onchip::kCastB32ToB16;
__aicore__ inline void FlushWord(__gm__ volatile uint32_t* p)
{
    __asm__ __volatile__("" ::: "memory");
    dcci((__gm__ uint64_t*)p, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    __asm__ __volatile__("" ::: "memory");
}
__aicore__ inline bool PollWord(__gm__ volatile uint32_t* p, uint32_t epoch)
{
    for (uint32_t q = 0; q < 2000000; ++q) {
        FlushWord(p);
        if (*p == epoch)
            return true;
    }
    return false;
}


__aicore__ inline uint32_t FrontRow(uint32_t step, uint32_t tileRows, uint32_t teamWidth, uint32_t side, uint32_t lane)
{
    if (tileRows == 128U && teamWidth == 4U) {
        return 64U * (side / 2U) + 32U * lane + 16U * (side % 2U) + step;
    }
    return 64U * (teamWidth * (step / 32U) + side) + 32U * lane + step % 32U;
}

// Three eight-float broadcasts per row. Each reduction is kept in FP32.
__aicore__ inline void KeyStats(
    LocalTensor<BF> key, LocalTensor<BF> query, LocalTensor<BF> kg, LocalTensor<BF> qg, LocalTensor<float> stats,
    uint32_t stripe, bool first, float keyScale = 1.f
)
{
    auto kp = (__ubuf__ BF*)key.GetPhyAddr();
    auto qp = (__ubuf__ BF*)query.GetPhyAddr();
    auto kgp = (__ubuf__ BF*)kg.GetPhyAddr();
    auto qgp = (__ubuf__ BF*)qg.GetPhyAddr();
    auto st = (__ubuf__ float*)stats.GetPhyAddr();
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        uint32_t count = 8;
        auto eight = Reg::UpdateMask<float>(count);
        Reg::RegTensor<BF> kb, qb, kgb, qgb;
        Reg::RegTensor<float> k, q, gk, gq, k2, q2, cross, tmp, part, old;
        // Hoist the four BF16 gamma pairs once per KeyStats call.  They stay FP32;
        // only these four pair registers are long-lived across the 32-row loop.
        Reg::RegTensor<float> gammaPair0, gammaPair1, gammaPair2, gammaPair3;
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kgb, kgp + 0);
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qgb, qgp + 0);
        Reg::Cast<float, BF, Up>(gk, kgb, all);
        Reg::Cast<float, BF, Up>(gq, qgb, all);
        Reg::Mul(gammaPair0, gk, gq, all);
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kgb, kgp + 64);
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qgb, qgp + 64);
        Reg::Cast<float, BF, Up>(gk, kgb, all);
        Reg::Cast<float, BF, Up>(gq, qgb, all);
        Reg::Mul(gammaPair1, gk, gq, all);
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kgb, kgp + 128);
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qgb, qgp + 128);
        Reg::Cast<float, BF, Up>(gk, kgb, all);
        Reg::Cast<float, BF, Up>(gq, qgb, all);
        Reg::Mul(gammaPair2, gk, gq, all);
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kgb, kgp + 192);
        Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qgb, qgp + 192);
        Reg::Cast<float, BF, Up>(gk, kgb, all);
        Reg::Cast<float, BF, Up>(gq, qgb, all);
        Reg::Mul(gammaPair3, gk, gq, all);
        for (uint16_t r = 0; r < 32; ++r) {
            Reg::RegTensor<float> kCarry, qCarry, kPlain, qPlain;
            // First square is exact in the accumulator. Keep the ordinary sum for Inf/NaN.
            Reg::Duplicate(kCarry, 0.f, all);
            Reg::Duplicate(qCarry, 0.f, all);
            Reg::Duplicate(cross, 0.f, all);
            {
                uint32_t at = r * 256 + 0 * 64;
                Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kb, kp + at);
                Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qb, qp + at);
                Reg::Cast<float, BF, Up>(k, kb, all);
                Reg::Cast<float, BF, Up>(q, qb, all);
                Reg::Muls(k, k, keyScale, all);
                Reg::Mul(k2, k, k, all);
                Reg::Adds(kPlain, k2, 0.f, all);
                Reg::Mul(q2, q, q, all);
                Reg::Adds(qPlain, q2, 0.f, all);
                Reg::Mul(tmp, k, q, all);
                Reg::Mul(tmp, tmp, gammaPair0, all);
                Reg::Add(cross, cross, tmp, all);
            }
            {
                uint32_t at = r * 256 + 1 * 64;
                Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kb, kp + at);
                Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qb, qp + at);
                Reg::Cast<float, BF, Up>(k, kb, all);
                Reg::Cast<float, BF, Up>(q, qb, all);
                Reg::Muls(k, k, keyScale, all);
                Reg::Mul(tmp, k, k, all);
                EngramRms::Accumulate(k2, kCarry, kPlain, tmp, all);
                Reg::Mul(tmp, q, q, all);
                EngramRms::Accumulate(q2, qCarry, qPlain, tmp, all);
                Reg::Mul(tmp, k, q, all);
                Reg::Mul(tmp, tmp, gammaPair1, all);
                Reg::Add(cross, cross, tmp, all);
            }
            {
                uint32_t at = r * 256 + 2 * 64;
                Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kb, kp + at);
                Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qb, qp + at);
                Reg::Cast<float, BF, Up>(k, kb, all);
                Reg::Cast<float, BF, Up>(q, qb, all);
                Reg::Muls(k, k, keyScale, all);
                Reg::Mul(tmp, k, k, all);
                EngramRms::Accumulate(k2, kCarry, kPlain, tmp, all);
                Reg::Mul(tmp, q, q, all);
                EngramRms::Accumulate(q2, qCarry, qPlain, tmp, all);
                Reg::Mul(tmp, k, q, all);
                Reg::Mul(tmp, tmp, gammaPair2, all);
                Reg::Add(cross, cross, tmp, all);
            }
            {
                uint32_t at = r * 256 + 3 * 64;
                Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(kb, kp + at);
                Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(qb, qp + at);
                Reg::Cast<float, BF, Up>(k, kb, all);
                Reg::Cast<float, BF, Up>(q, qb, all);
                Reg::Muls(k, k, keyScale, all);
                Reg::Mul(tmp, k, k, all);
                EngramRms::Accumulate(k2, kCarry, kPlain, tmp, all);
                Reg::Mul(tmp, q, q, all);
                EngramRms::Accumulate(q2, qCarry, qPlain, tmp, all);
                Reg::Mul(tmp, k, q, all);
                Reg::Mul(tmp, tmp, gammaPair3, all);
                Reg::Add(cross, cross, tmp, all);
            }
            auto dst = st + (stripe * 32 + r) * 24;
            EngramRms::StorePanel(dst, q2, qCarry, qPlain, first, all);
            EngramRms::StorePanel(dst + 8, k2, kCarry, kPlain, first, all);
            Reg::ReduceSum(part, cross, all);
            Reg::Duplicate(part, part, all);
            if (!first) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(old, dst + 16);
                Reg::Add(part, part, old, all);
            }
            Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(dst + 16, part, eight);
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void GateFromStats(LocalTensor<float> stats, LocalTensor<float> gate,
                                  uint32_t h, float epsilon, uint32_t rows)
{
    auto s = (__ubuf__ float*)stats.GetPhyAddr();
    auto g = (__ubuf__ float*)gate.GetPhyAddr();
    __VEC_SCOPE__
    {
        // Each lane reads one row's (sum, carry) for Query and Key plus the dot product.
        auto all = Reg::UpdateMask<float>(rows);
        Reg::RegTensor<uint32_t> index;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(index), 0);
        Reg::Muls(index, index, 24U, all);
        Reg::RegTensor<float> q, k, cross, one, score, root, sgn, pos, neg, zero, den;
        Reg::MaskReg pm, nm;
        Reg::Gather(q, s, index, all);
        Reg::Gather(k, s + 8, index, all);
        Reg::Gather(cross, s + 16, index, all);
        Reg::RegTensor<float> low, inverse;
        Reg::Gather(low, s + 1, index, all);
        EngramRms::InverseLanes(q, low, inverse, h, epsilon, all);
        Reg::Mul(score, cross, inverse, all);
        Reg::Gather(low, s + 9, index, all);
        EngramRms::InverseLanes(k, low, inverse, h, epsilon, all);
        Reg::Mul(score, score, inverse, all);
        Reg::Duplicate(one, 1.f, all);
        Reg::Duplicate(zero, 0.f, all);
        Reg::Duplicate(neg, -1.f, all);
        Reg::Muls(score, score, Geometry::scoreScale, all);
        Reg::Abs(root, score, all);
        Reg::Maxs(root, root, epsilon, all);
        Reg::Sqrt(root, root, all);
        Reg::CompareScalar<float, CMPMODE::GT>(pm, score, 0.f, all);
        Reg::CompareScalar<float, CMPMODE::LT>(nm, score, 0.f, all);
        Reg::Select(sgn, one, zero, pm);
        Reg::Select(sgn, neg, sgn, nm);
        Reg::Mul(root, root, sgn, all);
        Reg::Muls(root, root, -1.f, all);
        Reg::Exp(den, root, all);
        Reg::Adds(den, den, 1.f, all);
        Reg::Div(den, one, den, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(g, den, all);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void StoreValueMeanSquare(LocalTensor<BF> value, LocalTensor<float> mse, uint32_t h)
{
    auto v = (__ubuf__ BF*)value.GetPhyAddr();
    auto dst = (__ubuf__ float*)mse.GetPhyAddr();
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<BF> b;
        Reg::RegTensor<float> x, square, ss, part;
        Reg::RegTensor<float> correction, plainSum;
        EngramRms::Start(ss, correction, plainSum, all);
        for (uint16_t c = 0; c < static_cast<uint16_t>(h / 64U); ++c) {
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(b, v + c * 64);
            Reg::Cast<float, BF, Up>(x, b, all);
            Reg::Mul(square, x, x, all);
            EngramRms::Accumulate(ss, correction, plainSum, square, all);
        }
        EngramRms::Reduce(ss, correction, plainSum, all);
        Reg::Sub(part, ss, correction, all);
        Reg::Duplicate(ss, part, all);
        Reg::Muls(ss, ss, 1.f / h, all);
        uint32_t count = 8;
        auto eight = Reg::UpdateMask<float>(count);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(dst, ss, eight);
    }
    PipeBarrier<PIPE_V>();
}

// The gated delta is rounded to BF16 before postNorm(H), and residual
// is rounded separately after hidden + post_delta.
__aicore__ inline void NormalizeAndAddRow(
    LocalTensor<BF> value, LocalTensor<BF> hidden, LocalTensor<float> postGamma, LocalTensor<float> gate, uint32_t h,
    float epsilon
)
{
    auto vp = (__ubuf__ BF*)value.GetPhyAddr();
    auto hp = (__ubuf__ BF*)hidden.GetPhyAddr();
    auto pg = (__ubuf__ float*)postGamma.GetPhyAddr();
    auto gg = (__ubuf__ float*)gate.GetPhyAddr();
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<BF> vb, hb, db, gb, out;
        Reg::RegTensor<float> vf, hf, df, g, gamma, ss, sq, r;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(g, gg);
        Reg::RegTensor<float> correction, plainSum;
        EngramRms::Start(ss, correction, plainSum, all);
        for (uint16_t c = 0; c < static_cast<uint16_t>(h / 64U); ++c) {
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(vb, vp + c * 64);
            Reg::Cast<float, BF, Up>(vf, vb, all);
            Reg::Mul(vf, vf, g, all);
            Reg::Cast<BF, float, Down>(db, vf, all);
            Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(vp + c * 64, db, all);
            Reg::Cast<float, BF, Up>(df, db, all);
            Reg::Mul(sq, df, df, all);
            EngramRms::Accumulate(ss, correction, plainSum, sq, all);
        }
        EngramRms::Finish(ss, correction, plainSum, r, h, epsilon, all);
        for (uint16_t c = 0; c < static_cast<uint16_t>(h / 64U); ++c) {
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(db, vp + c * 64);
            Reg::Cast<float, BF, Up>(df, db, all);
            Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(gamma, pg + c * 64);
            Reg::Mul(df, df, r, all);
            Reg::Mul(df, df, gamma, all);
            Reg::Cast<BF, float, Down>(db, df, all);
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(hb, hp + c * 64);
            Reg::Cast<float, BF, Up>(hf, hb, all);
            Reg::Cast<float, BF, Up>(df, db, all);
            Reg::Add(hf, hf, df, all);
            Reg::Cast<BF, float, Down>(out, hf, all);
            Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(hp + c * 64, out, all);
        }
    }
    PipeBarrier<PIPE_V>();
}
// Early-tail UB map.  The Key ring remains the first 64 KiB; post-gate state
// is placed above it and never aliases a pending Key slot.
constexpr uint32_t kEarlyRingBytes = 64U * 1024U;
constexpr uint32_t kEarlyQueryBytes = 32U * 1024U;
constexpr uint32_t kEarlyStatsBytes = 36U * 1024U;
constexpr uint32_t kEarlyActiveBytes = 1024U;
constexpr uint32_t kEarlyPeerBytes = 3U * 1024U;
constexpr uint32_t kEarlyGateBytes = 2048U;
constexpr uint32_t kEarlyScratchBytes = 256U;
constexpr uint32_t kEarlyStatsFp = kEarlyRingBytes / 4U + kEarlyQueryBytes / 4U;
// Four 32-row stripes, one 32-byte FP32 broadcast per row. The last 4 KiB
// of UB are available after front coefficients and front scratch have retired.
constexpr uint32_t kMseBytes = 4U * 32U * 8U * sizeof(float);
constexpr uint32_t kMseFp = (ArenaBytes - kMseBytes) / sizeof(float);
constexpr uint32_t kTailFixedBytes = kEarlyRingBytes + kEarlyQueryBytes + kEarlyStatsBytes + kEarlyActiveBytes +
                                     kEarlyPeerBytes + kEarlyGateBytes + kEarlyScratchBytes;
static_assert(kMseBytes == 4096U && (ArenaBytes - kMseBytes) % 32U == 0U);
// Each stream uses one BF16 Value/hidden row per tail slot.  Two slots plus the
// BF16 post gamma remain below the 248 KiB UB budget.
static_assert(kTailFixedBytes + 10U * kHiddenSize <= ArenaBytes - kMseBytes);

__aicore__ inline void
MergeStatsIntoPeer(LocalTensor<float> local, LocalTensor<float> peer, uint32_t localRowBase, uint32_t count)
{
    auto lp = (__ubuf__ float*)local.GetPhyAddr();
    auto pp = (__ubuf__ float*)peer.GetPhyAddr();
    __VEC_SCOPE__
    {
        auto lane = EngramRms::MaskForCount(1U);
        Reg::RegTensor<float> left, right;
        for (uint16_t row = 0; row < static_cast<uint16_t>(count); ++row) {
            auto src = lp + (localRowBase + row) * 24U;
            auto dst = pp + row * 24U;
            EngramRms::MergePanel(dst, src, lane);
            EngramRms::MergePanel(dst + 8, src + 8, lane);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(left, src + 16);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(right, dst + 16);
            Reg::Add(left, left, right, lane);
            Reg::Store<float>(dst + 16, left, 1U);
        }
    }
    PipeBarrier<PIPE_V>();
}

template <typename EventT>
__aicore__ inline void EarlyTailStripe(
    LocalTensor<BF> arenaBf, LocalTensor<float> arenaFp, LocalTensor<float> stats, uint32_t statsBase,
    uint32_t localRowBase, GlobalTensor<BF> valueGm, GlobalTensor<BF> hiddenGm, GlobalTensor<BF> residualGm,
    uint64_t rowBase, uint32_t stripe, uint32_t lane, uint32_t stream, uint32_t h, uint64_t rows, uint32_t rowBegin,
    uint32_t rowCount, float epsilon, LocalTensor<float> postGamma, EventT load0, EventT load1, EventT store0,
    EventT store1, EventT toStore, EventT dmaScalar, uint32_t tailBf, uint32_t gateFp
)
{
    const uint32_t slotElements = 2U * h;
    const uint64_t first = rowBase + 64 * stripe + 32 * lane + rowBegin;
    const uint32_t count =
        first >= rows ? 0U : (rows - first < rowCount ? static_cast<uint32_t>(rows - first) : rowCount);
    if (count == 0U) {
        return;
    }
    auto gates = arenaFp[gateFp];
    GateFromStats(stats[statsBase + (localRowBase + rowBegin) * 24U], gates, h, epsilon, count);
    // Slot j stays live through MTE3. Its next MTE2 and V writers are fenced transitively.
    for (uint32_t q = 0; q <= count; ++q) {
        if (q < count) {
            uint32_t next = q & 1U;
            if (q >= 2) {
                if (!next)
                    WaitFlag<HardEvent::MTE3_MTE2>(store0);
                else
                    WaitFlag<HardEvent::MTE3_MTE2>(store1);
            }
            auto buffer = arenaBf[tailBf + next * slotElements];
            DataCopy(buffer, valueGm[(first + q) * h], h);
            DataCopy(buffer[h], hiddenGm[((first + q) * 4U + stream) * h], h);
            if (!next)
                SetFlag<HardEvent::MTE2_V>(load0);
            else
                SetFlag<HardEvent::MTE2_V>(load1);
        }
        if (!q)
            continue;
        const uint32_t slot = (q - 1) & 1U;
        const uint64_t row = first + q - 1U;
        auto val = arenaBf[tailBf + slot * slotElements];
        auto hid = val[h];
        if (!slot)
            WaitFlag<HardEvent::MTE2_V>(load0);
        else
            WaitFlag<HardEvent::MTE2_V>(load1);
        NormalizeAndAddRow(val, hid, postGamma, gates[q - 1U], h, epsilon);
        SetFlag<HardEvent::V_MTE3>(toStore);
        WaitFlag<HardEvent::V_MTE3>(toStore);
        DataCopy(residualGm[(row * 4U + stream) * h], hid, h);
        if (!slot)
            SetFlag<HardEvent::MTE3_MTE2>(store0);
        else
            SetFlag<HardEvent::MTE3_MTE2>(store1);
    }
    if (count)
        WaitFlag<HardEvent::MTE3_MTE2>(store0);
    if (count > 1U)
        WaitFlag<HardEvent::MTE3_MTE2>(store1);
    SetFlag<HardEvent::MTE3_S>(dmaScalar);
    WaitFlag<HardEvent::MTE3_S>(dmaScalar);
}

struct Panel {
    int stream;
    uint32_t col;
};
__aicore__ inline Panel At(uint32_t side, uint32_t p, uint32_t h)
{
    uint32_t n = h / 256, v = n / 2, j = KeySplitJ(h);
    if (p < v)
        return {-1, (side * v + p) * 256};
    if (p < v + n)
        return {static_cast<int>(side), (p - v) * 256};
    uint32_t x = p - v - n;
    if (!side)
        return {x < n - j ? 2 : 3, x * 256};
    return x < j ? Panel{2, (n - j + x) * 256} : Panel{3, (x - j) * 256};
}

template <bool HasBlockNorm>
__aicore__ inline void UpdateResidual(
    GM_ADDR xx, GM_ADDR hout, GM_ADDR hpost, GM_ADDR hres, GM_ADDR keyGamma, GM_ADDR queryGamma, GM_ADDR postGamma,
    GM_ADDR blockGamma, GM_ADDR valueCache, GM_ADDR residual, GM_ADDR memory, GM_ADDR keyWeights, GM_ADDR workspace, GM_ADDR decisions,
    uint64_t rows, uint32_t h, uint32_t blocks, float epsilon
)
{
#if defined(__DAV_VEC__)
    const uint32_t tileRows = TileRows(rows);
    const uint32_t stripes = tileRows / 64U;
    const uint32_t laneRows = tileRows / 2U;
    const uint32_t teamWidth = TeamWidth(rows);
    const uint32_t id = GetBlockIdx(), core = id / 2, lane = id % 2, side = core % teamWidth, team = core / teamWidth,
                   teams = blocks / teamWidth;
    uint64_t padded = (rows + 255) / 256 * 256;
    auto layout = MakeWorkspaceLayout(rows, h);
    GlobalTensor<BF> xg, hog, hg, vg, rg, kg, qg, memg, kwg;
    GlobalTensor<fp8_e4m3fn_t> qmg, qwg;
    GlobalTensor<float> hpg, hrg, statsTensor;
    GlobalTensor<float> pgg, blockG;
    xg.SetGlobalBuffer((__gm__ BF*)xx);
    hog.SetGlobalBuffer((__gm__ BF*)hout);
    hpg.SetGlobalBuffer((__gm__ float*)hpost);
    hrg.SetGlobalBuffer((__gm__ float*)hres);
    pgg.SetGlobalBuffer((__gm__ float*)postGamma);
    if constexpr (HasBlockNorm) {
        blockG.SetGlobalBuffer((__gm__ float*)blockGamma);
    }
    kg.SetGlobalBuffer((__gm__ BF*)keyGamma);
    qg.SetGlobalBuffer((__gm__ BF*)queryGamma);
    memg.SetGlobalBuffer((__gm__ BF*)memory);
    kwg.SetGlobalBuffer((__gm__ BF*)keyWeights);
    kwg.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    xg.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    hog.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    hg.SetGlobalBuffer((__gm__ BF*)(workspace + layout.hidden));
    vg.SetGlobalBuffer((__gm__ BF*)valueCache);
    rg.SetGlobalBuffer((__gm__ BF*)residual);
    qmg.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)(workspace + layout.quantMemory));
    qwg.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)(workspace + layout.quantWeights));
    auto flags = (__gm__ volatile uint32_t*)(workspace + layout.epochAck);
    auto own = flags + id * 64;
    auto peer = flags + (id ^ 2u) * 64;
    constexpr uint32_t nonce = 1U;
    statsTensor.SetGlobalBuffer((__gm__ float*)(workspace + layout.stats));
    auto decision = (__gm__ volatile uint32_t*)decisions + id * EngramWorkspace::kControlWords;
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, ArenaBytes);
    auto bf = arena.Get<BF>();
    auto fp = arena.Get<float>();
    auto load0 = pipe.AllocEventID<HardEvent::MTE2_V>();
    auto load1 = pipe.AllocEventID<HardEvent::MTE2_V>();
    auto store0 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    auto store1 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    auto toStore = pipe.AllocEventID<HardEvent::V_MTE3>();
    auto dmaScalar = pipe.AllocEventID<HardEvent::MTE3_S>();
    auto queryFree = pipe.AllocEventID<HardEvent::V_MTE2>();
    const uint32_t activeByte = kEarlyRingBytes + kEarlyQueryBytes + kEarlyStatsBytes;
    const uint32_t postBf = (activeByte + kEarlyActiveBytes) / 2U;
    const uint32_t peerFp = (activeByte + kEarlyActiveBytes + 4U * h) / 4U;
    const uint32_t gateFp = (activeByte + kEarlyActiveBytes + 4U * h + kEarlyPeerBytes) / 4U;
    const uint32_t tailBf =
        (activeByte + kEarlyActiveBytes + 4U * h + kEarlyPeerBytes + kEarlyGateBytes + kEarlyScratchBytes) / 2U;
    auto postG = fp[postBf / 2U];
    const uint32_t activeAiv = 2U * blocks;
    QuantizeFp8InputsPingPong(
        bf, memg, kwg, qmg, qwg, rows, h, activeAiv, id, load0, load1, store0, store1, toStore, dmaScalar
    );
    // Match quantizer cyclic work assignment for both memory and weights.
    auto valueRead = pipe.AllocEventID<HardEvent::V_S>();
    SetFlag<HardEvent::V_S>(valueRead);
    WaitFlag<HardEvent::V_S>(valueRead);
    const uint32_t chunks = rows * kMemoryWidth / 8192U;
    const uint32_t end = chunks + 4U * kMemoryWidth * h / 8192U;
    const uint32_t perGroup = tileRows * kMemoryWidth / 8192U;
    uint32_t localMask = 0U, localWeight = 0U;
    for (uint32_t i = 0, tile = id; tile < end; ++i, tile += activeAiv) {
        const float m = fp.GetValue(12288U + 8U * i);
        if (!(m <= 448.f)) {
            if (tile < chunks) {
                const uint32_t groupIndex = tile / perGroup;
                localMask |= groupIndex < 32U ? (1U << groupIndex) : 0xffffffffU;
            } else
                localWeight = 1U;
        }
    }
    pipe.ReleaseEventID<HardEvent::V_S>(valueRead);
    own[57] = localMask;
    own[58] = localWeight;
    own[56] = nonce;
    FlushWord(own + 56);
    uint32_t unsafeRows = 0U, unsafeWeights = 0U;
    auto guardRead = pipe.AllocEventID<HardEvent::V_S>();
    for (uint64_t group = team; group * tileRows < rows; group += teams) {
        uint64_t rowBase = group * tileRows;
        uint32_t epoch = (nonce << 16) | static_cast<uint32_t>(group + 1);
        uint32_t frontBase = RingBytes / 2, coeffBase = (RingBytes + 10U * h + 128U) / 4U;
        // Front-only area [112,168) KiB; reloaded per group before tail reuse.
        auto blockF = fp[28672U];
        if constexpr (HasBlockNorm) {
            DataCopy(blockF, blockG, 4U * h);
        }
        // Alternate two complete mHC rows around the live block gamma in UB.
        // The two coefficient buffers also contain independent RMS scratch.
        constexpr uint32_t secondFront = 172U * 1024U / sizeof(BF);
        static_assert(172U * 1024U + 5U * kHiddenSize * sizeof(BF) <= ArenaBytes);
        static_assert(28672U * sizeof(float) + 4U * kHiddenSize * sizeof(float) <= 172U * 1024U);
        const uint32_t count = tileRows / (teamWidth * 2U);
        // Tiling accepts complete 256-row groups, so both front slots are used.
        for (uint32_t step = 0; step <= count; ++step) {
            if (step < count) {
                const uint64_t row = rowBase + FrontRow(step, tileRows, teamWidth, side, lane);
                if (step >= 2U) {
                    WaitFlag<HardEvent::MTE3_MTE2>((step & 1U) ? store1 : store0);
                }
                auto target = bf[(step & 1U) ? secondFront : frontBase];
                auto weights = fp[coeffBase + (step & 1U) * 128U];
                DataCopy(target, xg[row * 4U * h], 4U * h);
                DataCopy(target[4U * h], hog[row * h], h);
                DataCopy(weights, hrg[row * 16U], 16U);
                DataCopyPad(weights[16U], hpg[row * 4U], DataCopyExtParams{1, 16, 0, 0, 0}, {false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>((step & 1U) ? load1 : load0);
            }
            if (!step) {
                continue;
            }
            const uint32_t r = step - 1U;
            const uint64_t row = rowBase + FrontRow(r, tileRows, teamWidth, side, lane);
            auto data = bf[(r & 1U) ? secondFront : frontBase];
            auto weights = fp[coeffBase + (r & 1U) * 128U];
            WaitFlag<HardEvent::MTE2_V>((r & 1U) ? load1 : load0);
            if constexpr (HasBlockNorm) {
                EngramFront::MixAndNormalizeRow(data, blockF, weights, weights[32U], h, epsilon);
            } else {
                EngramFront::MixResidualRow(data, weights, h);
            }
            SetFlag<HardEvent::V_MTE3>(toStore);
            WaitFlag<HardEvent::V_MTE3>(toStore);
            DataCopy(hg[row * 4U * h], data, 4U * h);
            SetFlag<HardEvent::MTE3_MTE2>((r & 1U) ? store1 : store0);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(store0);
        WaitFlag<HardEvent::MTE3_MTE2>(store1);
        SetFlag<HardEvent::MTE3_S>(dmaScalar);
        WaitFlag<HardEvent::MTE3_S>(dmaScalar);
        // The front pass has released the front buffers; only now load postNorm gamma.
        DataCopy(postG, pgg, h);
        SetFlag<HardEvent::MTE2_V>(load0);
        WaitFlag<HardEvent::MTE2_V>(load0);
        // Check the peer quantizers only once, after the independent front pass.
        if (group == team) {
            bool quantReady = true;
            for (uint32_t peerId = 0; peerId < activeAiv; ++peerId) {
                if (!PollWord(flags + static_cast<uint64_t>(peerId) * 64U + 56U, nonce)) {
                    quantReady = false;
                    break;
                }
                auto qstat = flags + static_cast<uint64_t>(peerId) * 64U;
                unsafeRows |= qstat[57];
                unsafeWeights |= qstat[58];
            }
            if (!quantReady) {
                ascendc_assert(false, "Quantization metadata timeout, lane=%u", id);
                unsafeWeights = 1U;
            }
        }
        own[0] = epoch;
        FlushWord(own);
        // A peer with the same lane produces the same 32 rows of each stripe.
        // Each waits only after publishing its own completed front, before MTE2.
        bool peerFrontReady = true;
        for (uint32_t t = 0; t < teamWidth; ++t) {
            if (t != side && !PollWord(flags + ((team * teamWidth + t) * 2 + lane) * 64, epoch))
                peerFrontReady = false;
        }
        if (!peerFrontReady)
            ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
        CrossCoreWaitFlag<4, PIPE_MTE2>(4);
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
        own[16] = epoch;
        FlushWord(own + 16);
        // Key data cannot arrive until both paired AIVs publish the decision.
        // Read Value only after all of this team's BF16 column writers have arrived.
        const uint32_t first = team * teamWidth * 2U, lanes = teamWidth * 2U;
        for (uint32_t t = 0; t < lanes; t += 2U) {
            if (!PollWord(flags + (first + t) * 64 + 16, epoch))
                ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
        }
        // The Key ring is still empty until the precision decision is published.
        // Reuse its two halves for alternate batches of four BF16 Value rows.
        constexpr uint32_t batch = 4U;
        static_assert(2U * batch * kHiddenSize * sizeof(BF) <= kEarlyRingBytes);
        const uint32_t samples = tileRows / lanes;
        const DataCopyExtParams valueCopy{batch, h * 2U, (lanes - 1U) * h * 2U, 0, 0};
        for (uint32_t step = 0; step <= samples; step += batch) {
            if (step < samples) {
                const uint64_t row = rowBase + id - first + step * lanes;
                auto next = bf[step % (2U * batch) * h];
                DataCopyPad(next, vg[row * h], valueCopy, {false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>((step / batch) % 2U ? load1 : load0);
            }
            if (step == 0U) {
                continue;
            }
            const uint32_t start = step - batch;
            auto current = bf[start % (2U * batch) * h];
            WaitFlag<HardEvent::MTE2_V>((start / batch) % 2U ? load1 : load0);
            for (uint32_t i = 0; i < batch; ++i) {
                StoreValueMeanSquare(current[i * h], fp[kMseFp + 8U * (start + i)], h);
            }
            SetFlag<HardEvent::V_MTE2>(queryFree);
            WaitFlag<HardEvent::V_MTE2>(queryFree);
        }
        SetFlag<HardEvent::V_S>(guardRead);
        WaitFlag<HardEvent::V_S>(guardRead);
        uint32_t risky = 0U;
        for (uint32_t r = 0; r < samples; ++r) {
            const float v2 = fp.GetValue(kMseFp + 8U * r);
            // Minimum Value RMS 1/4; use BF16 also outside the calibrated upper range.
            if (!(v2 >= 0.0625f && v2 <= 1.5625f))
                ++risky;
        }
        own[37] = risky;
        own[36] = epoch;
        FlushWord(own + 36);
        bool useFp8 = (unsafeWeights == 0U && ((unsafeRows >> group) & 1U) == 0U);
        for (uint32_t t = 0; t < lanes; ++t) {
            auto entry = flags + (first + t) * 64U;
            if (!PollWord(entry + 36, epoch)) {
                ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
                useFp8 = false;
            }
            if (entry[37] != 0U)
                useFp8 = false;
        }
        // Publish the selected precision before notifying this lane's AIC.
        decision[1] = useFp8 ? 2U : 1U;
        decision[0] = epoch;
        FlushWord(decision);
        CrossCoreSetFlag<4, PIPE_MTE3>(6);
        const float keyScale = useFp8 ? 1.f / 65536.f : 1.f;
        bool valuePeerReady = true;
        // Never wait for peer statistics while the Key producer can still fill UB.
        uint32_t seen[4] = {0, 0, 0, 0};
        const uint32_t n = h / 256, panelCount = n / 2 + 4 * n / teamWidth, j = KeySplitJ(h);
        const uint32_t StatsBase = kEarlyStatsFp;
        const uint32_t ActiveBase = activeByte / 2U;
        const uint32_t QueryBase = kEarlyRingBytes / 2U;
        bool localReady = false, localDone = false;
        uint32_t localCursor = 0;
        uint32_t k2Rows = 0;
        bool partialReady[2] = {false, false}, partialDone[2] = {false, false};
        const uint32_t expected2 = side ? j : n - j, expected3 = side ? n - j : j;
        auto activeKG = bf[ActiveBase], activeQG = bf[ActiveBase + 256];
        for (uint32_t p = n / 2; p < panelCount; ++p) {
            Panel panel = At(side, p, h);
            uint32_t stream = panel.stream;
            DataCopy(activeKG, kg[stream * h + panel.col], 256);
            DataCopy(activeQG, qg[stream * h + panel.col], 256);
            // The peers published all hidden rows before starting Key projection.
            // Prefetch the next Query independently of the next Fixpipe notification.
            const DataCopyExtParams queryCopy{32, 512, static_cast<uint32_t>((4 * h - 256) * 2), 0, 0};
            const uint64_t queryStart = ((rowBase + 32U * lane) * 4U + stream) * h + panel.col;
            DataCopyPad(bf[QueryBase], hg[queryStart], queryCopy, {false, 0, 0, 0});
            for (uint32_t stripe = 0; stripe < stripes; ++stripe) {
                auto query = bf[QueryBase + (stripe % 2) * SlotElements];
                CrossCoreWaitFlag<4, PIPE_MTE2>(stripe);
                SetFlag<HardEvent::MTE2_V>(load0);
                if (stripe + 1U < stripes) {
                    auto next = bf[QueryBase + ((stripe + 1U) % 2U) * SlotElements];
                    DataCopyPad(next, hg[queryStart + (stripe + 1U) * 64U * 4U * h], queryCopy, {false, 0, 0, 0});
                }
                WaitFlag<HardEvent::MTE2_V>(load0);
                const uint32_t statSlot = (teamWidth == 4 || stream < 2) ? 0U : stream - 1U;
                KeyStats(
                    bf[stripe * SlotElements], query, activeKG, activeQG, fp[StatsBase + statSlot * 128 * 24], stripe,
                    seen[stream] == 0, keyScale
                );
                SetFlag<HardEvent::V_MTE2>(queryFree);
                WaitFlag<HardEvent::V_MTE2>(queryFree);
                SetFlag<HardEvent::V_MTE3>(toStore);
                WaitFlag<HardEvent::V_MTE3>(toStore);
                // Return the UB stripe only after KeyStats has finished reading it.
                CrossCoreSetFlag<4, PIPE_MTE3>(8 + stripe);
            }
            ++seen[stream];
            if (teamWidth == 4)
                continue;
            if (stream == side && seen[stream] == n)
                localReady = true;
            if (stream >= 2) {
                const uint32_t kslot = stream - 2U;
                const uint32_t expected = stream == 2 ? expected2 : expected3;
                if (seen[stream] == expected && !partialReady[kslot]) {
                    auto localStats = fp[StatsBase + (stream - 1U) * 128U * 24U];
                    const uint64_t streamBase = static_cast<uint64_t>(kslot * 2U + side) * padded * 24U;
                    for (uint32_t stripe = (side ^ 1U); stripe < stripes; stripe += 2) {
                        uint64_t row = rowBase + 64 * stripe + 32 * lane;
                        DataCopy(statsTensor[streamBase + row * 24], localStats[stripe * 32 * 24], 32 * 24);
                    }
                    SetFlag<HardEvent::MTE3_S>(dmaScalar);
                    WaitFlag<HardEvent::MTE3_S>(dmaScalar);
                    own[stream == 2 ? 32 : 48] = epoch;
                    FlushWord(own + (stream == 2 ? 32 : 48));
                    partialReady[kslot] = true;
                }
            }
            // The final 14 panels leave enough time for 8 batches of 8 rows.
            // At most one batch per incoming panel; use the ordinary drain for the remainder.
            if (valuePeerReady && partialReady[0] && !partialDone[0]) {
                FlushWord(peer + 32);
                if (peer[32] == epoch) {
                    const uint32_t stripe = side + 2U * (k2Rows / 32U);
                    const uint32_t begin = k2Rows % 32U;
                    const uint64_t row = rowBase + 64 * stripe + 32 * lane;
                    const uint64_t peerBase = static_cast<uint64_t>(side ^ 1U) * padded * 24U;
                    auto localStats = fp[StatsBase + 128U * 24U];
                    auto peerBuf = fp[peerFp];
                    auto sub = peerBuf[begin * 24U];
                    DataCopy(sub, statsTensor[peerBase + (row + begin) * 24], 8U * 24U);
                    SetFlag<HardEvent::MTE2_V>(load0);
                    WaitFlag<HardEvent::MTE2_V>(load0);
                    MergeStatsIntoPeer(localStats, sub, stripe * 32U + begin, 8U);
                    EarlyTailStripe(
                        bf, fp, peerBuf, 0, 0, vg, hg, rg, rowBase, stripe, lane, 2U, h, rows, begin, 8U, epsilon,
                        postG, load0, load1, store0, store1, toStore, dmaScalar, tailBf, gateFp
                    );
                    k2Rows += 8U;
                    partialDone[0] = (k2Rows >= tileRows / 4U);
                }
            }
            // Once the local stream is complete, consume at most 12 rows after this
            // panel's four Key ACKs.  The AIC can therefore continue producing K2/K3
            // panels while the AIV drains the local stream tail.
            if (localReady && !localDone) {
                if (!valuePeerReady) {
                    FlushWord(peer + 16);
                    valuePeerReady = (*(__gm__ volatile uint32_t*)(peer + 16) == epoch);
                }
                if (valuePeerReady) {
                    uint32_t budget = 12U;
                    while (budget && localCursor < laneRows) {
                        uint32_t stripe = localCursor / 32U;
                        uint32_t begin = localCursor % 32U;
                        uint32_t count = budget < 32U - begin ? budget : 32U - begin;
                        EarlyTailStripe(
                            bf, fp, fp[StatsBase], 0, stripe * 32, vg, hg, rg, rowBase, stripe, lane, side, h, rows,
                            begin, count, epsilon, postG, load0, load1, store0, store1, toStore, dmaScalar, tailBf,
                            gateFp
                        );
                        localCursor += count;
                        budget -= count;
                    }
                    if (localCursor >= laneRows)
                        localDone = true;
                }
            }
        }
        // With four AICs a local Key already spans H. Fetch the four completion
        // words for the matching AIV lane after every stripe has been acknowledged.
        if (teamWidth == 4) {
            for (uint32_t t = 0; t < 4; ++t) {
                if (t != side && !PollWord(flags + ((team * 4 + t) * 2 + lane) * 64 + 16, epoch))
                    ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
            }
            if (seen[side] != n)
                ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
            for (uint32_t stripe = 0; stripe < stripes; ++stripe) {
                EarlyTailStripe(
                    bf, fp, fp[StatsBase], 0, stripe * 32, vg, hg, rg, rowBase, stripe, lane, side, h, rows, 0, 32,
                    epsilon, postG, load0, load1, store0, store1, toStore, dmaScalar, tailBf, gateFp
                );
            }
            CrossCoreSetFlag<4, PIPE_MTE3>(5);
            continue;
        }
        // All Key ACKs were emitted in the panel loop.  Only now is it legal to
        // block for the peer Value and any peer K2/K3 partial that was not ready
        // during production.
        if (!valuePeerReady) {
            if (PollWord(peer + 16, epoch))
                valuePeerReady = true;
            else
                ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
        }
        if (valuePeerReady && !localDone) {
            while (localCursor < laneRows) {
                uint32_t stripe = localCursor / 32U, begin = localCursor % 32U;
                uint32_t count = 16U < 32U - begin ? 16U : 32U - begin;
                EarlyTailStripe(
                    bf, fp, fp[StatsBase], 0, stripe * 32, vg, hg, rg, rowBase, stripe, lane, side, h, rows, begin,
                    count, epsilon, postG, load0, load1, store0, store1, toStore, dmaScalar, tailBf, gateFp
                );
                localCursor += count;
            }
            localDone = true;
        }
        for (uint32_t kslot = 0; kslot < 2; ++kslot)
            if (partialReady[kslot] && !partialDone[kslot]) {
                uint32_t flag = kslot == 0 ? 32U : 48U;
                if (!PollWord(peer + flag, epoch)) {
                    ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
                    continue;
                }
                uint32_t stream = kslot + 2U;
                auto localStats = fp[StatsBase + (stream - 1U) * 128U * 24U];
                auto peerBuf = fp[peerFp];
                for (uint32_t stripe = side; stripe < stripes; stripe += 2) {
                    const uint32_t before = 32U * (stripe / 2U);
                    const uint32_t begin = (!kslot && k2Rows > before) ? k2Rows - before : 0U;
                    if (begin >= 32U)
                        continue;
                    uint64_t row = rowBase + 64 * stripe + 32 * lane;
                    uint64_t peerBase = static_cast<uint64_t>(kslot * 2U + (side ^ 1U)) * padded * 24U;
                    DataCopy(peerBuf, statsTensor[peerBase + row * 24], 32 * 24);
                    SetFlag<HardEvent::MTE2_V>(load0);
                    WaitFlag<HardEvent::MTE2_V>(load0);
                    MergeStatsIntoPeer(localStats, peerBuf, stripe * 32, 32);
                    EarlyTailStripe(
                        bf, fp, peerBuf, 0, 0, vg, hg, rg, rowBase, stripe, lane, stream, h, rows, begin, 32U - begin,
                        epsilon, postG, load0, load1, store0, store1, toStore, dmaScalar, tailBf, gateFp
                    );
                }
                partialDone[kslot] = true;
            }
        CrossCoreSetFlag<4, PIPE_MTE3>(5);
    }
    PipeBarrier<PIPE_ALL>();
    pipe.ReleaseEventID<HardEvent::V_S>(guardRead);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(load0);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(load1);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(store0);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(store1);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(toStore);
    pipe.ReleaseEventID<HardEvent::MTE3_S>(dmaScalar);
    pipe.ReleaseEventID<HardEvent::V_MTE2>(queryFree);
#endif
}
} // namespace DynamicPanel
