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

namespace Fp8DualBackward {
__aicore__ inline void GateFp8Dual(const Args& a, uint32_t worker)
{
    using namespace bgv;
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, 248 * 1024);
    auto b = arena.Get<BF>();
    auto f = arena.Get<float>();

    const uint32_t h = a.h;
    auto encoded = b.ReinterpretCast<F8>();
    GlobalTensor<F8> dkeys;
    dkeys.SetGlobalBuffer((__gm__ F8*)a.acc);
    auto keyBytes = (__ubuf__ F8*)b.GetPhyAddr() + 4 * h;
    const bool keep = (a.flags & 2U) ? (62U * h <= 61888 * 4) : (58U * h <= 61888 * 4);
    const uint32_t streams = keep ? 4 : 1;
    auto fp = (__ubuf__ float*)f.GetPhyAddr();
    auto bp = (__ubuf__ BF*)b.GetPhyAddr();
    auto pg = fp + 7 * h / 2;
    auto dvalue = pg + h;
    auto dpost = dvalue + h;
    auto gamma = dpost + h;
    auto corr = gamma + 2 * streams * h;
    auto scal = fp + 61888;
    GlobalTensor<BF> dy, delta, key, hid, kg, qg, proj, dh, value, post16;
    GlobalTensor<float> post32, part, score, gate;
    dy.SetGlobalBuffer((__gm__ BF*)a.dy);
    delta.SetGlobalBuffer((__gm__ BF*)a.delta);
    key.SetGlobalBuffer((__gm__ BF*)a.key);
    hid.SetGlobalBuffer((__gm__ BF*)a.hidden);
    value.SetGlobalBuffer((__gm__ BF*)a.value);
    kg.SetGlobalBuffer((__gm__ BF*)a.kg);
    qg.SetGlobalBuffer((__gm__ BF*)a.qg);
    proj.SetGlobalBuffer((__gm__ BF*)a.proj);
    dh.SetGlobalBuffer((__gm__ BF*)a.dhidden);
    post16.SetGlobalBuffer((__gm__ BF*)a.pg);
    post32.SetGlobalBuffer((__gm__ float*)a.pg);
    score.SetGlobalBuffer((__gm__ float*)a.score);
    gate.SetGlobalBuffer((__gm__ float*)a.gate);
    part.SetGlobalBuffer((__gm__ float*)a.partial + worker * 14 * h);
    if (a.flags & 2U) {
        DataCopy(f[7 * h / 2], post32, h);
        In();
    } else {
        DataCopy(b, post16, h);
        In();
        Cast(f[7 * h / 2], b, RoundMode::CAST_NONE, h);
    }
    Duplicate(f[11 * h / 2], 0.f, (1 + 2 * streams) * h);
    if ((a.flags & 2U) && keep)
        Duplicate(f[13 * h / 2 + 8 * h], 0.f, h);
    if (!keep) {
        Out();
        for (uint32_t i = 0; i < 8; i++)
            DataCopy(part[i * h], f[11 * h / 2], h);
    }
    PipeBarrier<PIPE_ALL>();
    // Publish at most four aligned bands. AIC can consume dMemory for a
    // completed band without waiting for the later tokens or the mHC tail.
    const uint32_t band = ((a.t + 1023) / 1024) * 256;
    for (uint32_t first = 0, wave = 0; first < a.t; first += band, ++wave) {
        const uint32_t stop = (first + band < a.t) ? first + band : a.t;
        for (uint32_t row = first + worker; row < stop; row += 64) {
            DataCopy(b[4 * h], value[row * h], h);
            DataCopyPad(
                f[61888], score[4 * row], DataCopyExtParams{1U, 16U, 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0}
            );
            DataCopyPad(
                f[61896], gate[4 * row], DataCopyExtParams{1U, 16U, 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0, 0, 0}
            );
            Duplicate(f[9 * h / 2], 0.f, h);
            for (uint32_t r = 0; r < 4; r++) {
                const uint32_t off = (4 * row + r) * h;
                DataCopy(b, dy[off], h);
                DataCopy(b[h], delta[off], h);
                DataCopy(b[2 * h], key[off], h);
                DataCopy(b[3 * h], hid[off], h);
                DataCopy(b[5 * h], kg[r * h], h);
                DataCopy(b[6 * h], qg[r * h], h);
                if (!keep) {
                    DataCopy(f[13 * h / 2], part[r * h], h);
                    DataCopy(f[15 * h / 2], part[(4 + r) * h], h);
                }
                In();
                auto gk = gamma + (keep ? r * h : 0);
                auto gq = gk + streams * h;
                const float ih = 1.f / h;
                const bool compensated = (a.flags & 2U) && keep;
                __VEC_SCOPE__
                {
                    Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<BF> br;
                    Reg::RegTensor<float> u, k, q, x, y, w, tmp, zero, uy, ir, ik, iq, mean;
                    // Recompute the three forward inverse RMS values from the rounded activations.
                    Reg::RegTensor<float> deltaSum, deltaCarry, deltaOrdinary;
                    Reg::RegTensor<float> keySum, keyCarry, keyOrdinary;
                    Reg::RegTensor<float> querySum, queryCarry, queryOrdinary;
                    Reg::Duplicate(zero, 0.f, all);
                    EngramRms::Start(deltaSum, deltaCarry, deltaOrdinary, all);
                    EngramRms::Start(keySum, keyCarry, keyOrdinary, all);
                    EngramRms::Start(querySum, queryCarry, queryOrdinary, all);
                    Reg::Duplicate(uy, 0.f, all);
                    for (uint16_t j = 0; j < static_cast<uint16_t>(h / 64); j++) {
                        uint32_t i = j * 64;
                        GB_READ(u, bp + h + i);
                        GB_READ(k, bp + 2 * h + i);
                        GB_READ(q, bp + 3 * h + i);
                        GB_READ(y, bp + i);
                        Reg::LoadAlign(w, pg + i);
                        Reg::Mul(tmp, u, u, all);
                        EngramRms::Accumulate(deltaSum, deltaCarry, deltaOrdinary, tmp, all);
                        Reg::Mul(tmp, k, k, all);
                        EngramRms::Accumulate(keySum, keyCarry, keyOrdinary, tmp, all);
                        Reg::Mul(tmp, q, q, all);
                        EngramRms::Accumulate(querySum, queryCarry, queryOrdinary, tmp, all);
                        Reg::Mul(y, y, w, all);
                        Reg::Mul(tmp, u, y, all);
                        Reg::Add(uy, uy, tmp, all);
                    }
                    EngramRms::Reduce(deltaSum, deltaCarry, deltaOrdinary, all);
                    EngramRms::Inverse<true>(deltaSum, deltaCarry, ir, static_cast<float>(h), 1.e-6f, all);
                    EngramRms::Finish(keySum, keyCarry, keyOrdinary, ik, static_cast<float>(h), 1.e-6f, all);
                    EngramRms::Finish(querySum, queryCarry, queryOrdinary, iq, static_cast<float>(h), 1.e-6f, all);
                    Reg::ReduceSum(tmp, uy, all);
                    Reg::Duplicate(tmp, tmp, all);
                    Reg::Muls(tmp, tmp, ih, all);
                    Reg::Mul(mean, tmp, ir, all);
                    Reg::RegTensor<float> gradGate, v, g, s, dp, dv, n, dd, ds, p;
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(g, scal + 8 + r);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, scal + r);
                    // Contract the VJP of RMSNorm(gate * Value) analytically.
                    // dGate = eps * dot(dY * gamma, Value) / (g^2*mean(V^2)+eps)^1.5
                    Reg::RegTensor<float> valueSum, valueCarry, valueOrdinary, gateInv;
                    EngramRms::Start(valueSum, valueCarry, valueOrdinary, all);
                    Reg::Duplicate(gradGate, 0.f, all);
                    for (uint16_t j = 0; j < static_cast<uint16_t>(h / 64); j++) {
                        uint32_t i = j * 64;
                        GB_READ(y, bp + i);
                        GB_READ(u, bp + h + i);
                        GB_READ(v, bp + 4 * h + i);
                        Reg::LoadAlign(w, pg + i);
                        Reg::LoadAlign(dp, dpost + i);
                        Reg::LoadAlign(dv, dvalue + i);
                        Reg::Mul(n, u, ir, all);
                        if (compensated) {
                            Reg::RegTensor<float> carry;
                            Reg::LoadAlign(carry, corr + i);
                            EngramRms::AddPostGradient(dp, carry, y, u, ir, deltaCarry, all);
                            Reg::StoreAlign(corr + i, carry, all);
                        } else {
                            Reg::Mul(tmp, y, n, all);
                            Reg::Add(dp, dp, tmp, all);
                        }
                        Reg::StoreAlign(dpost + i, dp, all);
                        Reg::Mul(dd, y, w, all);
                        Reg::Mul(tmp, n, mean, all);
                        Reg::Sub(dd, dd, tmp, all);
                        Reg::Mul(dd, dd, ir, all);
                        Reg::Cast<BF, float, Down>(br, dd, all);
                        Reg::Cast<float, BF, Up>(dd, br, all);
                        Reg::Mul(tmp, dd, g, all);
                        Reg::Add(dv, dv, tmp, all);
                        Reg::StoreAlign(dvalue + i, dv, all);
                        Reg::Mul(tmp, v, v, all);
                        EngramRms::Accumulate(valueSum, valueCarry, valueOrdinary, tmp, all);
                        Reg::Mul(tmp, y, w, all);
                        Reg::Mul(tmp, tmp, v, all);
                        Reg::Add(gradGate, gradGate, tmp, all);
                    }

                    // The analytic FP8 gate derivative uses gate^2 times the unrounded Value norm.
                    Reg::Mul(valueSum, valueSum, g, all);
                    Reg::Mul(valueSum, valueSum, g, all);
                    Reg::Mul(valueCarry, valueCarry, g, all);
                    Reg::Mul(valueCarry, valueCarry, g, all);
                    Reg::Mul(valueOrdinary, valueOrdinary, g, all);
                    Reg::Mul(valueOrdinary, valueOrdinary, g, all);
                    EngramRms::Finish(valueSum, valueCarry, valueOrdinary, gateInv, static_cast<float>(h), 1.e-6f, all);
                    Reg::Muls(tmp, gradGate, 1.e-6f, all);
                    Reg::ReduceSum(tmp, tmp, all);
                    Reg::Duplicate(tmp, tmp, all);
                    Reg::Mul(tmp, tmp, gateInv, all);
                    Reg::Mul(tmp, tmp, gateInv, all);
                    Reg::Mul(tmp, tmp, gateInv, all);
                    Reg::Mul(p, g, g, all);
                    Reg::Sub(p, g, p, all);
                    Reg::Mul(ds, tmp, p, all);
                    Reg::MaskReg active;
                    Reg::Abs(tmp, s, all);
                    Reg::CompareScalar<float, CMPMODE::GT>(active, tmp, 1.e-6f, all);
                    Reg::Maxs(tmp, tmp, 1.e-6f, all);
                    Reg::Sqrt(tmp, tmp, all);
                    Reg::Muls(tmp, tmp, 2.f, all);
                    Reg::Div(ds, ds, tmp, all);
                    Reg::Select(ds, ds, zero, active);
                    Reg::RegTensor<float> scale;
                    Reg::Duplicate(scale, ih, all);
                    Reg::Sqrt(scale, scale, all);
                    Reg::Mul(ds, ds, scale, all);
                    // dot(nKey*gammaK,nQuery*gammaQ)/H == saved score/sqrt(H).
                    Reg::Mul(s, s, scale, all);
                    Reg::RegTensor<float> wk, wq, dk, dq, dkg, dqg, t1, t2;
                    for (uint16_t j = 0; j < static_cast<uint16_t>(h / 64); j++) {
                        uint32_t i = j * 64;
                        GB_READ(y, bp + i);
                        GB_READ(k, bp + 2 * h + i);
                        GB_READ(q, bp + 3 * h + i);
                        GB_READ(wk, bp + 5 * h + i);
                        GB_READ(wq, bp + 6 * h + i);
                        Reg::Mul(k, k, ik, all);
                        Reg::Mul(q, q, iq, all);
                        Reg::Mul(t1, k, wk, all);
                        Reg::Mul(t2, q, wq, all);
                        Reg::LoadAlign(dkg, gk + i);
                        Reg::LoadAlign(dqg, gq + i);
                        Reg::Mul(tmp, k, t2, all);
                        Reg::Mul(tmp, tmp, ds, all);
                        Reg::Add(dkg, dkg, tmp, all);
                        Reg::Mul(tmp, q, t1, all);
                        Reg::Mul(tmp, tmp, ds, all);
                        Reg::Add(dqg, dqg, tmp, all);
                        Reg::StoreAlign(gk + i, dkg, all);
                        Reg::StoreAlign(gq + i, dqg, all);
                        Reg::Mul(dk, t2, wk, all);
                        Reg::Mul(tmp, k, s, all);
                        Reg::Sub(dk, dk, tmp, all);
                        Reg::Mul(dk, dk, ds, all);
                        Reg::Mul(dk, dk, ik, all);
                        Reg::Mul(dq, t1, wq, all);
                        Reg::Mul(tmp, q, s, all);
                        Reg::Sub(dq, dq, tmp, all);
                        Reg::Mul(dq, dq, ds, all);
                        Reg::Mul(dq, dq, iq, all);
                        Reg::Cast<BF, float, Down>(br, dq, all);
                        Reg::Cast<float, BF, Up>(dq, br, all);
                        Reg::Add(dq, dq, y, all);
                        Reg::RegTensor<F8> quantKey;
                        Reg::Cast<F8, float, ToEight>(quantKey, dk, all);
                        Reg::StoreAlign<F8, Reg::StoreDist::DIST_PACK4_B32>(keyBytes + i, quantKey, all);
                        GB_WRITE(bp + 3 * h + i, dq);
                    }
                }
                Out();
                DataCopy(dkeys[(r * a.t + row) * h], encoded[4 * h], h);
                DataCopy(dh[off], b[3 * h], h);
                if (!keep) {
                    DataCopy(part[r * h], f[13 * h / 2], h);
                    DataCopy(part[(4 + r) * h], f[15 * h / 2], h);
                }
                PipeBarrier<PIPE_ALL>();
            }
            // Use the two halves of proj as hi and lo byte planes.
            using Hi = fp8_e4m3fn_t;
            auto first = (__ubuf__ Hi*)b.GetPhyAddr();
            auto second = (__ubuf__ F8*)b.GetPhyAddr() + h;
            __VEC_SCOPE__
            {
                Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                Reg::RegTensor<float> val, exact, diff;
                Reg::RegTensor<Hi> high;
                Reg::RegTensor<F8> low;
                for (uint16_t j = 0; j < static_cast<uint16_t>(h / 64); j++) {
                    Reg::LoadAlign(val, dvalue + j * 64);
                    // E4M3FN has no infinity. Bound the high part before conversion
                    // and keep the excess in the E5M2 residual, using the original val.
                    Reg::Mins(exact, val, 448.0f, all);
                    Reg::Maxs(exact, exact, -448.0f, all);
                    Reg::Cast<Hi, float, ToEight>(high, exact, all);
                    Reg::Cast<float, Hi, Up>(exact, high, all);
                    Reg::Sub(diff, val, exact, all);
                    // Outside E4M3 range, use the rounded E5M2 value to refine
                    // the first plane. Keep the original split for in-range values.
                    Reg::MaskReg large;
                    Reg::RegTensor<float> magnitude;
                    Reg::Abs(magnitude, val, all);
                    Reg::CompareScalar<float, CMPMODE::GT>(large, magnitude, 448.0f, all);
                    Reg::Select(diff, val, diff, large);
                    Reg::Cast<F8, float, ToEight>(low, diff, all);
                    Reg::Cast<float, F8, Up>(diff, low, all);
                    Reg::Sub(diff, val, diff, all);
                    Reg::Mins(diff, diff, 448.0f, all);
                    Reg::Maxs(diff, diff, -448.0f, all);
                    Reg::Select(exact, diff, exact, large);
                    Reg::Cast<Hi, float, ToEight>(high, exact, all);
                    Reg::StoreAlign<Hi, Reg::StoreDist::DIST_PACK4_B32>(first + j * 64, high, all);
                    Reg::StoreAlign<F8, Reg::StoreDist::DIST_PACK4_B32>(second + j * 64, low, all);
                }
            }
            Out();
            GlobalTensor<F8> planes;
            planes.SetGlobalBuffer((__gm__ F8*)a.proj);
            DataCopy(planes[row * h], encoded, h);
            DataCopy(planes[(a.t + row) * h], encoded[h], h);
            PipeBarrier<PIPE_ALL>();
        }
        SyncAll();
        CrossCoreSetFlag<4, PIPE_MTE3>(6 + wave);
    }
    Out();
    DataCopy(part[8 * h], f[11 * h / 2], h);
    if ((a.flags & 2U) && keep) {
        // Publish the low part separately so cancellation across workers cannot erase it.
        DataCopy(part[13 * h], f[13 * h / 2 + 8 * h], h);
    }
    if (keep)
        DataCopy(part, f[13 * h / 2], 8 * h);
    PipeBarrier<PIPE_ALL>();
}
} // namespace Fp8DualBackward
