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
#include <xpu_kernels/engram_mhc/common__residual_front.hpp>
#include <xpu_kernels/engram_mhc/fp8__waves__workspace_layout.hpp>
#include <xpu_kernels/engram_mhc/common__vector_primitives.hpp>
namespace Fp8Waves {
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
            EngramRms::Start(k2, kCarry, kPlain, all);
            EngramRms::Start(q2, qCarry, qPlain, all);
            Reg::Duplicate(cross, 0.f, all);
            {
                uint32_t at = r * 256 + 0 * 64;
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

__aicore__ inline void GateFromStats(LocalTensor<float> stats, LocalTensor<float> gate, uint32_t h, float epsilon)
{
    auto s = (__ubuf__ float*)stats.GetPhyAddr();
    auto g = (__ubuf__ float*)gate.GetPhyAddr();
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> q, k, cross, one, score, root, sgn, pos, neg, zero, den;
        Reg::MaskReg pm, nm;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(q, s);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(k, s + 8);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(cross, s + 16);
        Reg::RegTensor<float> low, inverse;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(low, s + 1);
        EngramRms::Inverse(q, low, inverse, h, epsilon, all);
        Reg::Mul(score, cross, inverse, all);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(low, s + 9);
        EngramRms::Inverse(k, low, inverse, h, epsilon, all);
        Reg::Mul(score, score, inverse, all);
        Reg::Duplicate(one, 1.f, all);
        Reg::Duplicate(zero, 0.f, all);
        Reg::Duplicate(neg, -1.f, all);
        Reg::Muls(score, score, Geometry::scoreScale, all);
        uint32_t count = 8;
        auto eight = Reg::UpdateMask<float>(count);
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(g, score, eight);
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
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM>(g + 64, den, eight);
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
    LocalTensor<BF> value, LocalTensor<BF> hidden, LocalTensor<BF> postGamma, LocalTensor<float> gate, uint32_t h,
    float epsilon
)
{
    auto vp = (__ubuf__ BF*)value.GetPhyAddr();
    auto hp = (__ubuf__ BF*)hidden.GetPhyAddr();
    auto pg = (__ubuf__ BF*)postGamma.GetPhyAddr();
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
            Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(gb, pg + c * 64);
            Reg::Cast<float, BF, Up>(gamma, gb, all);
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
    uint32_t rowCount, float epsilon, LocalTensor<BF> postGamma, EventT load0, EventT load1, EventT store0,
    EventT store1, EventT toStore, EventT dmaScalar, uint32_t tailBf, uint32_t gateFp
)
{
    const uint32_t slotElements = 2U * h;
    const uint64_t first = rowBase + 64 * stripe + 32 * lane + rowBegin;
    const uint32_t count =
        first >= rows ? 0U : (rows - first < rowCount ? static_cast<uint32_t>(rows - first) : rowCount);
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
        auto score = arenaFp[gateFp + slot * 256U], gate = score[64U];
        if (!slot)
            WaitFlag<HardEvent::MTE2_V>(load0);
        else
            WaitFlag<HardEvent::MTE2_V>(load1);
        GateFromStats(stats[statsBase + (localRowBase + rowBegin + q - 1U) * 24U], score, h, epsilon);
        NormalizeAndAddRow(val, hid, postGamma, gate, h, epsilon);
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
    GM_ADDR blockGamma, GM_ADDR valueCache, GM_ADDR residual, GM_ADDR workspace, uint64_t rows, uint32_t h, uint32_t blocks, float epsilon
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
    GlobalTensor<BF> xg, hog, hg, vg, rg, kg, qg;
    GlobalTensor<float> hpg, hrg, statsTensor;
    GlobalTensor<float> blockG;
    if constexpr (HasBlockNorm) {
        blockG.SetGlobalBuffer((__gm__ float*)blockGamma);
    }
    GlobalTensor<BF> pgg;
    xg.SetGlobalBuffer((__gm__ BF*)xx);
    hog.SetGlobalBuffer((__gm__ BF*)hout);
    hpg.SetGlobalBuffer((__gm__ float*)hpost);
    hrg.SetGlobalBuffer((__gm__ float*)hres);
    pgg.SetGlobalBuffer((__gm__ BF*)postGamma);
    kg.SetGlobalBuffer((__gm__ BF*)keyGamma);
    qg.SetGlobalBuffer((__gm__ BF*)queryGamma);
    xg.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    hog.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    hg.SetGlobalBuffer((__gm__ BF*)(workspace + layout.hidden));
    vg.SetGlobalBuffer((__gm__ BF*)valueCache);
    rg.SetGlobalBuffer((__gm__ BF*)residual);
    auto flags = (__gm__ volatile uint32_t*)(workspace + layout.epochAck);
    auto own = flags + id * 64;
    auto peer = flags + (id ^ 2u) * 64;
    constexpr uint32_t nonce = 1U;
    statsTensor.SetGlobalBuffer((__gm__ float*)(workspace + layout.stats));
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
    const uint32_t peerFp = (activeByte + kEarlyActiveBytes + 2U * h) / 4U;
    const uint32_t gateFp = (activeByte + kEarlyActiveBytes + 2U * h + kEarlyPeerBytes) / 4U;
    const uint32_t tailBf =
        (activeByte + kEarlyActiveBytes + 2U * h + kEarlyPeerBytes + kEarlyGateBytes + kEarlyScratchBytes) / 2U;
    auto postG = bf[postBf];
    // All five operands are already E4M3FN. Start MhcPost on both lanes immediately.
    uint32_t wave = 0;
    for (uint64_t start = 0; start * tileRows < rows;) {
        const uint32_t teamWidth = ActiveOwners(rows, start);
        const uint32_t team = core / teamWidth, side = core % teamWidth;
        const uint64_t group = start + team;
        start += blocks / teamWidth;
        // Each pass uses disjoint ready words until all four Key owners finish.
        flags = (__gm__ volatile uint32_t*)(workspace + layout.epochAck) + wave * EngramWorkspace::kFlagStride;
        own = flags + id * 64;
        peer = flags + (id ^ 2U) * 64;
        uint64_t rowBase = group * tileRows;
        uint32_t epoch = (nonce << 16) | static_cast<uint32_t>(group + 1);
        uint32_t frontBase = RingBytes / 2, coeffBase = (RingBytes + 10U * h + 128U) / 4U;
        auto coeff = fp[coeffBase];
        // Front pass uses [64,134) KiB for x and h_out. Leave 1 KiB for coefficients
        // and RMS scratch before gamma in [135,247) KiB. Tail reuses this space.
        constexpr uint32_t gammaOffset = 135U * 1024U;
        static_assert(RingBytes + 10U * Geometry::hidden + 512U <= gammaOffset);
        static_assert(gammaOffset + 4U * Geometry::hidden * sizeof(float) <= ArenaBytes);
        auto blockF = fp[gammaOffset / sizeof(float)];
        if constexpr (HasBlockNorm) {
            DataCopy(blockF, blockG, 4U * h);
        }
        bool frontUsed = false;
        for (uint32_t r = 0; r < tileRows / (teamWidth * 2U); ++r) {
            uint32_t stripe = teamWidth * (r / 32U) + side;
            // In an eight-AIC group, two neighbouring sides form one stream pair.
            // The pair owns a 64-row band; sub selects its 16-row half and lane
            // selects the second 32-row lane.  The ordinary 2/4-core layout remains
            // stripe based.
            uint64_t row = teamWidth == 8U
                               ? rowBase + 64U * (side / 2U) + 32U * lane + 16U * (side & 1U) + r
                               : (tileRows == 128U ? rowBase + 64U * (side / 2U) + 32U * lane + 16U * (side & 1U) + r
                                                   : rowBase + 64U * stripe + 32U * lane + r % 32U);
            if (row >= rows)
                continue;
            if (frontUsed)
                WaitFlag<HardEvent::MTE3_MTE2>(store0);
            auto data = bf[frontBase];
            DataCopy(data, xg[row * 4 * h], 4 * h);
            DataCopy(data[4 * h], hog[row * h], h);
            DataCopy(coeff, hrg[row * 16], 16);
            DataCopyPad(coeff[16], hpg[row * 4], DataCopyExtParams{1, 16, 0, 0, 0}, {false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(load0);
            WaitFlag<HardEvent::MTE2_V>(load0);
            if constexpr (HasBlockNorm) {
                EngramFront::MixAndNormalizeRow(data, blockF, coeff, fp[coeffBase + 32U], h, epsilon);
            } else {
                EngramFront::MixResidualRow(data, coeff, h);
            }
            SetFlag<HardEvent::V_MTE3>(toStore);
            WaitFlag<HardEvent::V_MTE3>(toStore);
            DataCopy(hg[row * 4 * h], data, 4 * h);
            SetFlag<HardEvent::MTE3_MTE2>(store0);
            frontUsed = true;
        }
        if (frontUsed)
            WaitFlag<HardEvent::MTE3_MTE2>(store0);
        SetFlag<HardEvent::MTE3_S>(dmaScalar);
        WaitFlag<HardEvent::MTE3_S>(dmaScalar);
        // The front pass has released the front buffers; only now load postNorm gamma.
        DataCopy(postG, pgg, h);
        SetFlag<HardEvent::MTE2_V>(load0);
        WaitFlag<HardEvent::MTE2_V>(load0);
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
        // Width eight is a pair-wide Key split: side 0/1 share stream 0, 2/3
        // share stream 1, and so on.  Each side computes 14 panels, publishes the
        // two stripes owned by its partner, and then merges the partner's partial
        // statistics before consuming its own two stripes.  Each pair owns one stream.
        if (teamWidth == 8U) {
            const uint32_t stream = side / 2U, sub = side & 1U;
            const uint32_t StatsBase = kEarlyStatsFp;
            const uint32_t ActiveBase = activeByte / 2U;
            const uint32_t QueryBase = kEarlyRingBytes / 2U;
            const float keyScale = 1.f;
            ++wave;
            auto activeKG = bf[ActiveBase], activeQG = bf[ActiveBase + 256U];
            for (uint32_t p = 0; p < 14U; ++p) {
                const uint32_t col = (sub * 14U + p) * 256U;
                DataCopy(activeKG, kg[stream * h + col], 256U);
                DataCopy(activeQG, qg[stream * h + col], 256U);
                SetFlag<HardEvent::MTE2_V>(load0);
                WaitFlag<HardEvent::MTE2_V>(load0);
                for (uint32_t stripe = 0; stripe < stripes; ++stripe) {
                    CrossCoreWaitFlag<4, PIPE_MTE2>(stripe);
                    auto query = bf[QueryBase + (stripe % 2U) * SlotElements];
                    const uint64_t row = rowBase + 64U * stripe + 32U * lane;
                    const uint32_t valid = row < rows ? static_cast<uint32_t>(rows - row < 32U ? rows - row : 32U) : 0U;
                    if (valid) {
                        DataCopyPad(
                            query, hg[(row * 4U + stream) * h + col],
                            DataCopyExtParams{
                                static_cast<uint16_t>(valid), 512U, static_cast<uint32_t>((4U * h - 256U) * 2U), 0, 0
                            },
                            {false, 0, 0, 0}
                        );
                        if (valid < 32U)
                            Duplicate(query[valid * 256U], static_cast<BF>(0.f), (32U - valid) * 256U);
                    } else
                        Duplicate(query, static_cast<BF>(0.f), SlotElements);
                    SetFlag<HardEvent::MTE2_V>(load0);
                    WaitFlag<HardEvent::MTE2_V>(load0);
                    KeyStats(
                        bf[stripe * SlotElements], query, activeKG, activeQG, fp[StatsBase], stripe, p == 0U, keyScale
                    );
                    SetFlag<HardEvent::V_MTE2>(queryFree);
                    WaitFlag<HardEvent::V_MTE2>(queryFree);
                    SetFlag<HardEvent::V_MTE3>(toStore);
                    WaitFlag<HardEvent::V_MTE3>(toStore);
                    // Return the UB stripe only after KeyStats has finished reading it.
                    CrossCoreSetFlag<4, PIPE_MTE3>(8U + stripe);
                }
            }
            // Each half writes the stripes its partner must merge.  The stream base
            // keeps the four streams disjoint in the GM partial-stat area.
            auto localStats = fp[StatsBase];
            const uint64_t which = static_cast<uint64_t>(stream) * padded * 24U;
            SetFlag<HardEvent::V_MTE3>(toStore);
            WaitFlag<HardEvent::V_MTE3>(toStore);
            for (uint32_t stripe = sub ^ 1U; stripe < stripes; stripe += 2U) {
                const uint64_t row = rowBase + 64U * stripe + 32U * lane;
                DataCopy(statsTensor[which + row * 24U], localStats[stripe * 32U * 24U], 32U * 24U);
            }
            SetFlag<HardEvent::MTE3_S>(dmaScalar);
            WaitFlag<HardEvent::MTE3_S>(dmaScalar);
            own[32] = epoch;
            FlushWord(own + 32U);
            if (!PollWord(peer + 32U, epoch))
                ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
            for (uint32_t t = 0; t < teamWidth; ++t) {
                if (t != side && !PollWord(flags + ((team * teamWidth + t) * 2U + lane) * 64U + 16U, epoch))
                    ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
            }
            auto peerBuf = fp[peerFp];
            for (uint32_t stripe = sub; stripe < stripes; stripe += 2U) {
                const uint64_t row = rowBase + 64U * stripe + 32U * lane;
                DataCopy(peerBuf, statsTensor[which + row * 24U], 32U * 24U);
                SetFlag<HardEvent::MTE2_V>(load0);
                WaitFlag<HardEvent::MTE2_V>(load0);
                MergeStatsIntoPeer(localStats, peerBuf, stripe * 32U, 32U);
                EarlyTailStripe(
                    bf, fp, peerBuf, 0, 0, vg, hg, rg, rowBase, stripe, lane, stream, h, rows, 0, 32U, epsilon, postG,
                    load0, load1, store0, store1, toStore, dmaScalar, tailBf, gateFp
                );
            }
            CrossCoreSetFlag<4, PIPE_MTE3>(5);
            continue;
        }
        // Consume a full Value row only after both AICs have published their 14 panels.
        const uint32_t first = team * teamWidth * 2U, lanes = teamWidth * 2U;
        for (uint32_t t = 0; t < lanes; t += 2U) {
            if (!PollWord(flags + (first + t) * 64 + 16, epoch))
                ascendc_assert(false, "Incomplete row group, lane=%u epoch=%u", id, epoch);
        }
        ++wave;
        constexpr float keyScale = 1.f;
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
            SetFlag<HardEvent::MTE2_V>(load0);
            WaitFlag<HardEvent::MTE2_V>(load0);
            for (uint32_t stripe = 0; stripe < stripes; ++stripe) {
                CrossCoreWaitFlag<4, PIPE_MTE2>(stripe);
                auto query = bf[QueryBase + (stripe % 2) * SlotElements];
                uint64_t row = rowBase + 64 * stripe + 32 * lane;
                uint32_t valid = row < rows ? static_cast<uint32_t>(rows - row < 32 ? rows - row : 32) : 0;
                if (valid) {
                    DataCopyPad(
                        query, hg[(row * 4 + stream) * h + panel.col],
                        DataCopyExtParams{
                            static_cast<uint16_t>(valid), 512, static_cast<uint32_t>((4 * h - 256) * 2), 0, 0
                        },
                        {false, 0, 0, 0}
                    );
                    if (valid < 32)
                        Duplicate(query[valid * 256], static_cast<BF>(0.f), (32 - valid) * 256);
                } else
                    Duplicate(query, static_cast<BF>(0.f), SlotElements);
                SetFlag<HardEvent::MTE2_V>(load0);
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
                    partialDone[0] = (k2Rows >= 64U);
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

    pipe.ReleaseEventID<HardEvent::MTE2_V>(load0);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(load1);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(store0);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(store1);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(toStore);
    pipe.ReleaseEventID<HardEvent::MTE3_S>(dmaScalar);
    pipe.ReleaseEventID<HardEvent::V_MTE2>(queryFree);
#endif
}
} // namespace Fp8Waves
