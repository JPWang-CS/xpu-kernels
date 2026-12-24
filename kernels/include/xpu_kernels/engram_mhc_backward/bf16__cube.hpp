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

namespace Bf16Backward {
// W is [D,H]. dW uses memory^T @ dProjection; dMemory uses dProjection @ W^T.
// Four 128 x 128 FP32 accumulators stay live for an entire 256 x 256 output panel.
constexpr FixpipeConfig GradToGm = {CO2Layout::ROW_MAJOR, false};
class GradCubeBf16 {
    using BF = bfloat16_t;
    using F8 = fp8_e5m2_t;
    TPipe pipe;
    int32_t freeLo, freeHi;
    TBuf<TPosition::A1> l1a[4];
    TBuf<TPosition::B1> l1b[4];
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c[4];
    LocalTensor<BF> al[4], bl[4], at, bt;
    LocalTensor<float> c[4];
    GlobalTensor<BF> da, db, out;

  public:
    __aicore__ inline void Init()
    {
        freeLo = pipe.AllocEventID<HardEvent::M_MTE1>();
        freeHi = pipe.AllocEventID<HardEvent::M_MTE1>();
        for (uint32_t j = 0; j < 4; j++) {
            pipe.InitBuffer(l1a[j], 65536);
            pipe.InitBuffer(l1b[j], 65536);
            pipe.InitBuffer(l0c[j], 65536);
            al[j] = l1a[j].Get<BF>();
            bl[j] = l1b[j].Get<BF>();
            c[j] = l0c[j].Get<float>();
            SetFlag<HardEvent::FIX_M>(j);
            SetFlag<HardEvent::MTE1_MTE2>(j);
        }
        pipe.InitBuffer(l0a, 65536);
        pipe.InitBuffer(l0b, 65536);
        at = l0a.Get<BF>();
        bt = l0b.Get<BF>();
        SetFlag<HardEvent::M_MTE1>(freeLo);
        SetFlag<HardEvent::M_MTE1>(freeHi);
    }
    template <bool Weight> __aicore__ inline void BfPanel(const Args& a, uint32_t head, uint32_t m, uint32_t n)
    {
        const uint32_t depth = Weight ? a.t : a.h;
        const uint32_t ld = Weight ? a.h : a.k;
        const uint32_t mc = Weight ? a.k - m : a.t - m;
        const uint32_t nc = ld - n;
        const uint16_t rows = mc < 256 ? 128 : 256;
        const uint16_t cols = nc < 256 ? 128 : 256;
        const uint32_t steps = depth / 128;
        const uint32_t count = 1;
        LoadData2DParamsV2 la{}, lb{};
        la.mStep = 8;
        la.kStep = 8;
        la.srcStride = Weight ? 8 : rows / 16;
        la.dstStride = 8;
        la.ifTranspose = Weight;
        lb.mStep = 8;
        lb.kStep = 8;
        lb.srcStride = Weight ? 8 : cols / 16;
        lb.dstStride = 8;
        lb.ifTranspose = Weight;
        if constexpr (Weight) {
            out.SetGlobalBuffer(head == 0 ? (__gm__ BF*)a.dwv : (__gm__ BF*)a.dwk + (head - 1) * a.h * a.k);
        } else {
            out.SetGlobalBuffer((__gm__ BF*)a.dmem);
        }
        for (uint32_t r = 0; r < count; r++) {
            const uint32_t v = Weight ? head : r;
            __gm__ BF* dp = (__gm__ BF*)a.proj + v * a.t * a.h;
            if constexpr (Weight) {
                da.SetGlobalBuffer((__gm__ BF*)a.mem + m);
                db.SetGlobalBuffer(dp + n);
            } else {
                da.SetGlobalBuffer(dp + m * a.h);
                db.SetGlobalBuffer((v == 0 ? (__gm__ BF*)a.wv : (__gm__ BF*)a.wk + (v - 1) * a.k * a.h) + n * a.h);
            }
            // Four circular L1 slots. The two halves of each L0 operand have separate lifetimes.
            for (uint32_t tick = 0; tick < steps + 3; tick++) {
                if (tick < steps) {
                    const uint32_t j = tick % 4;
                    const uint32_t off = tick * 128;
                    WaitFlag<HardEvent::MTE1_MTE2>(j);
                    if constexpr (Weight) {
                        DataCopy(al[j], da[off * a.k], Nd2NzParams{1, 128, rows, 0, a.k, 128, 1, 0});
                        DataCopy(bl[j], db[off * a.h], Nd2NzParams{1, 128, cols, 0, a.h, 128, 1, 0});
                    } else {
                        DataCopy(al[j], da[off], Nd2NzParams{1, rows, 128, 0, a.h, rows, 1, 0});
                        DataCopy(bl[j], db[off], Nd2NzParams{1, cols, 128, 0, a.h, cols, 1, 0});
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(j);
                }
                if (tick < 3)
                    continue;
                const uint32_t s = tick - 3, j = s % 4;
                WaitFlag<HardEvent::MTE2_MTE1>(j);
                WaitFlag<HardEvent::M_MTE1>(freeLo);
                LoadData(at, al[j], la);
                LoadData(bt, bl[j], lb);
                SetFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::M_MTE1>(freeHi);
                if (rows == 256)
                    LoadData(at[16384], al[j][Weight ? 16384 : 2048], la);
                if (cols == 256)
                    LoadData(bt[16384], bl[j][Weight ? 16384 : 2048], lb);
                SetFlag<HardEvent::MTE1_M>(1);
                SetFlag<HardEvent::MTE1_MTE2>(j);
                const bool init = (r == 0 && s == 0);
                const bool last = Weight && s + 1 == steps;
                WaitFlag<HardEvent::MTE1_M>(0);
                if (init)
                    WaitFlag<HardEvent::FIX_M>(0);
                Mmad(c[0], at, bt, MmadParams(128, 128, 128, 0, false, init));
                if (last)
                    SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::MTE1_M>(1);
                if (cols == 256) {
                    if (init)
                        WaitFlag<HardEvent::FIX_M>(1);
                    Mmad(c[1], at, bt[16384], MmadParams(128, 128, 128, 0, false, init));
                    if (last)
                        SetFlag<HardEvent::M_FIX>(1);
                }
                if (rows == 256) {
                    if (init)
                        WaitFlag<HardEvent::FIX_M>(2);
                    Mmad(c[2], at[16384], bt, MmadParams(128, 128, 128, 0, false, init));
                    if (last)
                        SetFlag<HardEvent::M_FIX>(2);
                }
                SetFlag<HardEvent::M_MTE1>(freeLo);
                if (rows == 256 && cols == 256) {
                    if (init)
                        WaitFlag<HardEvent::FIX_M>(3);
                    Mmad(c[3], at[16384], bt[16384], MmadParams(128, 128, 128, 0, false, init));
                    if (last)
                        SetFlag<HardEvent::M_FIX>(3);
                }
                SetFlag<HardEvent::M_MTE1>(freeHi);
            }
        }
        if constexpr (Weight)
            for (uint32_t q = 0; q < 4; q++) {
                const uint32_t y = q / 2 * 128, x = q % 2 * 128;
                if (y < rows && x < cols) {
                    WaitFlag<HardEvent::M_FIX>(q);
                    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
                    p.mSize = 128;
                    p.nSize = 128;
                    p.srcStride = 128;
                    p.dstStride = ld;
                    p.quantPre = QuantMode_t::F322BF16;
                    Fixpipe<BF, float, GradToGm>(out[(m + y) * ld + n + x], c[q], p);
                    SetFlag<HardEvent::FIX_M>(q);
                }
            }
    }
    template <bool Weight> __aicore__ inline void KeyPanel(const Args& a, uint32_t head, uint32_t m, uint32_t n)
    {
        const uint32_t depth = Weight ? a.t : a.h;
        const uint32_t ld = Weight ? a.h : a.k;
        const uint32_t mc = Weight ? a.k - m : a.t - m;
        const uint32_t nc = ld - n;
        const uint16_t rows = mc < 256 ? 128 : 256;
        const uint16_t cols = nc < 256 ? 128 : 256;
        const uint32_t steps = depth / 256;
        LocalTensor<F8> al[4], bl[4];
        for (uint32_t u = 0; u < 4; u++) {
            al[u] = l1a[u].Get<F8>();
            bl[u] = l1b[u].Get<F8>();
        }
        auto at = l0a.Get<F8>();
        auto bt = l0b.Get<F8>();
        GlobalTensor<F8> da, db;
        auto keys = (__gm__ F8*)a.acc;
        auto emb = keys + 4 * a.t * a.h;
        auto weights = emb + a.t * a.k;
        const uint32_t count = Weight ? 1 : 4;
        LoadData2DParamsV2 la{}, lb{};
        la.mStep = Weight ? 16 : 8;
        la.kStep = Weight ? 4 : 8;
        la.srcStride = 16;
        la.dstStride = 8;
        la.ifTranspose = Weight;
        lb.mStep = Weight ? 16 : 8;
        lb.kStep = Weight ? 4 : 8;
        lb.srcStride = 16;
        lb.dstStride = 8;
        lb.ifTranspose = Weight;
        if constexpr (Weight) {
            out.SetGlobalBuffer(head == 0 ? (__gm__ BF*)a.dwv : (__gm__ BF*)a.dwk + (head - 1) * a.h * a.k);
        } else {
            out.SetGlobalBuffer((__gm__ BF*)a.dmem);
        }
        for (uint32_t r = 0; r < count; r++) {
            const uint32_t v = Weight ? head - 1 : r;
            auto dp = keys + v * a.t * a.h;
            if constexpr (Weight) {
                da.SetGlobalBuffer(emb + m);
                db.SetGlobalBuffer(dp + n);
            } else {
                da.SetGlobalBuffer(dp + m * a.h);
                db.SetGlobalBuffer(weights + v * a.k * a.h + n * a.h);
            }
            // Four circular L1 slots. The two halves of each L0 operand have separate lifetimes.
            for (uint32_t tick = 0; tick < steps + 3; tick++) {
                if (tick < steps) {
                    const uint32_t j = tick % 4;
                    const uint32_t off = tick * 256;
                    WaitFlag<HardEvent::MTE1_MTE2>(j);
                    if constexpr (Weight) {
                        DataCopy(al[j], da[off * a.k], Nd2NzParams{1, 256, rows, 0, a.k, 256, 1, 0});
                        DataCopy(bl[j], db[off * a.h], Nd2NzParams{1, 256, cols, 0, a.h, 256, 1, 0});
                    } else {
                        DataCopy(al[j], da[off], Nd2NzParams{1, rows, 256, 0, a.h, rows, 1, 0});
                        DataCopy(bl[j], db[off], Nd2NzParams{1, cols, 256, 0, a.h, cols, 1, 0});
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(j);
                }
                if (tick < 3)
                    continue;
                const uint32_t s = tick - 3, j = s % 4;
                WaitFlag<HardEvent::MTE2_MTE1>(j);
                WaitFlag<HardEvent::M_MTE1>(freeLo);
                LoadData(at, al[j], la);
                LoadData(bt, bl[j], lb);
                SetFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::M_MTE1>(freeHi);
                if (rows == 256)
                    LoadData(at[32768], al[j][Weight ? 32768 : 4096], la);
                if (cols == 256)
                    LoadData(bt[32768], bl[j][Weight ? 32768 : 4096], lb);
                SetFlag<HardEvent::MTE1_M>(1);
                SetFlag<HardEvent::MTE1_MTE2>(j);
                const bool init = (Weight && s == 0);
                const bool last = (r + 1 == count && s + 1 == steps);
                WaitFlag<HardEvent::MTE1_M>(0);
                if (init)
                    WaitFlag<HardEvent::FIX_M>(0);
                Mmad(c[0], at, bt, MmadParams(128, 128, 256, 0, false, init));
                if (last)
                    SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::MTE1_M>(1);
                if (cols == 256) {
                    if (init)
                        WaitFlag<HardEvent::FIX_M>(1);
                    Mmad(c[1], at, bt[32768], MmadParams(128, 128, 256, 0, false, init));
                    if (last)
                        SetFlag<HardEvent::M_FIX>(1);
                }
                if (rows == 256) {
                    if (init)
                        WaitFlag<HardEvent::FIX_M>(2);
                    Mmad(c[2], at[32768], bt, MmadParams(128, 128, 256, 0, false, init));
                    if (last)
                        SetFlag<HardEvent::M_FIX>(2);
                }
                SetFlag<HardEvent::M_MTE1>(freeLo);
                if (rows == 256 && cols == 256) {
                    if (init)
                        WaitFlag<HardEvent::FIX_M>(3);
                    Mmad(c[3], at[32768], bt[32768], MmadParams(128, 128, 256, 0, false, init));
                    if (last)
                        SetFlag<HardEvent::M_FIX>(3);
                }
                SetFlag<HardEvent::M_MTE1>(freeHi);
            }
        }
        for (uint32_t q = 0; q < 4; q++) {
            const uint32_t y = q / 2 * 128, x = q % 2 * 128;
            if (y < rows && x < cols) {
                WaitFlag<HardEvent::M_FIX>(q);
                FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
                p.mSize = 128;
                p.nSize = 128;
                p.srcStride = 128;
                p.dstStride = ld;
                p.quantPre = QuantMode_t::F322BF16;
                Fixpipe<BF, float, GradToGm>(out[(m + y) * ld + n + x], c[q], p);
                SetFlag<HardEvent::FIX_M>(q);
            }
        }
    }
    __aicore__ inline void Run(const Args& a)
    {
        uint32_t tm = (a.t + 255) / 256, dm = (a.k + 255) / 256, hn = (a.h + 255) / 256;
        uint32_t core = GetBlockIdx();
        const uint32_t band = (a.t + 1023) / 1024;
        for (uint32_t first = 0, wave = 0; first < tm; first += band, ++wave) {
            CrossCoreWaitFlag<4, PIPE_MTE2>(6 + wave);
            CrossCoreWaitFlag<4, PIPE_MTE2>(22 + wave);
            uint32_t stop = (first + band < tm ? first + band : tm) * dm;
            uint32_t offset = first * dm;
            for (uint32_t task = offset + (core + 32 - offset % 32) % 32; task < stop; task += 32) {
                const uint32_t i = offset + GroupPanel(task - offset, (stop - offset) / dm, dm);
                BfPanel<false>(a, 0, i / dm * 256, i % dm * 256);
                KeyPanel<false>(a, 0, i / dm * 256, i % dm * 256);
            }
        }
        core = (core + 32 - (tm * dm) % 32) % 32;
        for (uint32_t z = core; z < 5 * dm * hn; z += 32) {
            uint32_t i = GroupPanel(z % (dm * hn), dm, hn);
            if (z < dm * hn)
                BfPanel<true>(a, 0, i / hn * 256, i % hn * 256);
            else
                KeyPanel<true>(a, z / (dm * hn), i / hn * 256, i % hn * 256);
        }
        WaitFlag<HardEvent::M_MTE1>(freeLo);
        WaitFlag<HardEvent::M_MTE1>(freeHi);
        for (uint32_t j = 0; j < 4; j++) {
            WaitFlag<HardEvent::FIX_M>(j);
            WaitFlag<HardEvent::MTE1_MTE2>(j);
        }
    }
};
} // namespace Bf16Backward
