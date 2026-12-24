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
#include <xpu_kernels/muon_gram_ns/arch35__muon_common.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__matmul_cube.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__norm_scale.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__control_fold.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__wide_update.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__square_weight.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__gram_epilogue.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__fp16_convert.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__spectrum_check.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__direct_final.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__prefix_three.hpp>
#include <xpu_kernels/muon_gram_ns/arch35__adaptive_plan.hpp>

namespace NS {
using namespace AscendC;

template <bool pad>
__aicore__ inline void CopyLogical(GM_ADDR dense, GM_ADDR padded, int rows, int cols, int k, int m, int cores)
{
    using namespace AscendC;
    constexpr int elements = 16384;
    constexpr int line = 16;
    constexpr int maxRows = 64;
    GlobalTensor<half> raw;
    GlobalTensor<half> aligned;
    raw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dense), static_cast<uint64_t>(rows) * cols);
    aligned.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(padded), static_cast<uint64_t>(k) * m);
    LocalTensor<half> buf(TPosition::VECIN, 0, elements);
    const int pitch = m < elements ? m : elements;
    const int stripe = elements / pitch < maxRows ? elements / pitch : maxRows;
    const int end = pad ? k : rows;
    for (int row = GetBlockIdx() * stripe; row < end; row += cores * 2 * stripe) {
        const int height = end - row < stripe ? end - row : stripe;
        const int valid = rows - row < height ? rows - row : height;
        for (int col = 0; col < m; col += pitch) {
            const int width = m - col < pitch ? m - col : pitch;
            const int active = cols - col < width ? cols - col : width;
            const uint64_t from = static_cast<uint64_t>(row) * cols + col;
            const uint64_t to = static_cast<uint64_t>(row) * m + col;
            if constexpr (pad) {
                if (valid < height || active < width) {
                    Duplicate(buf, static_cast<half>(0), height * width);
                    PipeBarrier<PIPE_ALL>();
                }
                if (valid > 0 && active > 0) {
                    DataCopyParams load{static_cast<uint16_t>(valid), static_cast<uint16_t>(active / line),
                                        static_cast<uint16_t>((cols - active) / line),
                                        static_cast<uint16_t>((width - active) / line)};
                    DataCopy(buf, raw[from], load);
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopyParams store{static_cast<uint16_t>(height), static_cast<uint16_t>(width / line), 0,
                                     static_cast<uint16_t>((m - width) / line)};
                DataCopy(aligned[to], buf, store);
            } else if (active > 0) {
                DataCopyParams load{static_cast<uint16_t>(height), static_cast<uint16_t>(active / line),
                                    static_cast<uint16_t>((m - active) / line), 0};
                DataCopy(buf, aligned[to], load);
                PipeBarrier<PIPE_ALL>();
                DataCopyParams store{static_cast<uint16_t>(height), static_cast<uint16_t>(active / line), 0,
                                     static_cast<uint16_t>((cols - active) / line)};
                DataCopy(raw[from], buf, store);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
}

struct Chain {
    GM_ADDR src;
    GM_ADDR dst;
    GM_ADDR ws;
    int m, k, cores;
    float a, b, c;
    int logicalM = 0;
    int rawRows = 0;
    int rawCols = 0;
    bool directSix = false;
    bool restart = false;
    bool finishFull = true;
    bool prefixThree = false;

    __aicore__ inline bool UseFusedSquare() const
    {
        // The training SYRK gate for the second product uses the unpadded square dimension.
        constexpr int minReduction = 4096;
        constexpr int syrkTile = 256;
        return logicalM < minReduction || logicalM % syrkTile != 0;
    }

    __aicore__ inline GM_ADDR Acc() { return ws + CONTROL_BYTES; }
    __aicore__ inline GM_ADDR X() { return Acc() + 4ULL * m * k; }
    __aicore__ inline GM_ADDR Plane(int index) { return Acc() + 6ULL * m * k + CONTROL_BYTES + 2ULL * m * m * index; }

    template <int op>
    __aicore__ inline bool Stage()
    {
        // The first Gram reads the original BF16 input. Its destination and the
        // conversion buffers are disjoint; all AIVs join after the conversion.
        if constexpr (op == Norm) {
            if ASCEND_IS_AIC {
                const bool native = restart && m == k;
                GramCube::Run<bfloat16_t>(src, src, Acc(), m, m, k, !native, native, GetBlockIdx(), cores, true);
            }
        }
        if ASCEND_IS_AIV {
            int block = GetBlockIdx();
            int blocks = cores * 2;
            if constexpr (op == NormPrescaled) {
                StrictNorm(src, ws, m, k, block, blocks, true);
            } else if constexpr (op == Norm) {
                StrictNorm(src, ws, m, k, block, blocks, false);
            } else if constexpr (op == Convert) {
                ExactConvert(src, ws, m, k, block, blocks);
            } else if constexpr (op == GramZ || op == Advance) {
                StateVector(ws, m, k, op == Advance, block, blocks);
            } else {
                StrictScale(src, ws, m, k, block, blocks);
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll();
            if constexpr (op == Norm || op == NormPrescaled || op == Convert || op == GramZ || op == Advance) {
                if (block == 0) {
                    GramFold::Read(ws, m, k, blocks, op, restart);
                    PipeBarrier<PIPE_ALL>();
                }
                SyncAll();
            }
        }
        if constexpr (op == Norm) {
            return true;
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag(2);
        }
        // Latch the current decision before the acknowledgement allows the next fold to overwrite it.
        bool accepted = true;
        if constexpr (op == Convert || op == GramZ || op == Advance) {
            accepted = Accepted();
        }
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<2, PIPE_MTE3>(2);
            CrossCoreWaitFlag(4);
            if constexpr (op == Convert)
                SyncAll();
        }
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<2, PIPE_FIX>(4);
        }
        return accepted;
    }

    __aicore__ inline bool Accepted()
    {
        GlobalTensor<int32_t> control;
        control.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws), 16);
        DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(control);
        return control.GetValue(4) != 0;
    }

    __aicore__ inline bool NeedsPrescale()
    {
        GlobalTensor<int32_t> control;
        control.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws + 64), 16);
        DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(control);
        return control.GetValue(1) != 0;
    }

    template <typename T>
    __aicore__ inline void Product(GM_ADDR l, GM_ADDR r, int h, int w, int depth, bool ta, bool tb, bool upper,
                                   GM_ADDR transposeOut = nullptr)
    {
        if ASCEND_IS_AIC {
            GramCube::Run<T>(l, r, Acc(), h, w, depth, ta, tb, GetBlockIdx(), cores, upper, transposeOut);
            CrossCoreSetFlag<2, PIPE_FIX>(3);
        }
        if ASCEND_IS_AIV {
            CrossCoreWaitFlag(3);
            SyncAll();
        }
    }

    __aicore__ inline void Coefficients(int i)
    {
        if (i == 0) {
            a = 4.0848f;
            b = -6.8946f;
            c = 2.927f;
        }
        if (i == 1) {
            a = 3.9505f;
            b = -6.3029f;
            c = 2.6377f;
        }
        if (i == 2) {
            a = 3.7418f;
            b = -5.5913f;
            c = 2.3037f;
        }
        if (i == 3) {
            a = 2.8769f;
            b = -3.1427f;
            c = 1.2046f;
        }
        if (i == 4) {
            a = 2.8366f;
            b = -3.0525f;
            c = 1.2012f;
        }
    }

    __aicore__ inline void FinishRestart(int firstRound)
    {
        const bool fusedSquare = UseFusedSquare();
        const bool nativeSquare = m == k;
        GM_ADDR alternate = Acc() + 2ULL * m * k;
        GM_ADDR weighted = Plane(fusedSquare ? 3 : 2);
        for (int i = firstRound; i < 5; ++i) {
            Coefficients(i);
            GM_ADDR current = (firstRound == 4 || (i & 1)) ? alternate : X();
            GM_ADDR next = i == 4 ? dst : ((i & 1) ? X() : alternate);
            // Native squares store X directly. Other inputs store X transposed.
            if ASCEND_IS_AIC {
                MultiplyBF16(current, current, Plane(0), m, m, k, !nativeSquare, nativeSquare, GetBlockIdx(), cores,
                             true);
            }
            Join();
            if ASCEND_IS_AIC {
                if (fusedSquare) {
                    GramCube::Run<bfloat16_t, float>(Plane(0), Plane(0), Plane(1), m, m, m, false, true, GetBlockIdx(),
                                                     cores, true);
                } else {
                    MultiplyBF16(Plane(0), Plane(0), Plane(1), m, m, m, false, true, GetBlockIdx(), cores, true);
                }
                CrossCoreSetFlag<2, PIPE_FIX>(3);
            }
            if ASCEND_IS_AIV {
                CrossCoreWaitFlag(3);
                SyncAll();
                if (fusedSquare) {
                    WideUpdate::Combine<float>(Plane(0), Plane(1), weighted, m, b, c, cores * 2);
                } else {
                    WideUpdate::Combine(Plane(0), Plane(1), weighted, m, b, c, cores * 2);
                }
            }
            FinishVector();
            if ASCEND_IS_AIC {
                GM_ADDR left = nativeSquare ? weighted : current;
                GM_ADDR right = nativeSquare ? current : weighted;
                GramCube::Run<bfloat16_t, float, true>(left, right, nullptr, k, m, m, false, !nativeSquare,
                                                       GetBlockIdx(), cores, false);
            }
            if ASCEND_IS_AIV {
                WideUpdate::Consume(current, next, k, m, a, cores);
            }
            FinishVector();
        }
    }

    __aicore__ inline void ExactFallback()
    {
        // Each AIC must consume the decision before Norm overwrites the control line.
        FinishVector();
        if ASCEND_IS_AIV {
            SyncAll();
        }
        // Restart from src using the Norm already collected before Fast().
        if (NeedsPrescale()) {
            Stage<NormPrescaled>();
        }
        Stage<Scale>();
        GM_ADDR alternate = Acc() + 2ULL * m * k;
        GM_ADDR weighted = Plane(2);
        const bool native = m == k;
        const bool fp32Square = UseFusedSquare();
        for (int i = 0; i < 5; ++i) {
            Coefficients(i);
            GM_ADDR current = (i & 1) ? alternate : X();
            GM_ADDR next = i == 4 ? dst : ((i & 1) ? X() : alternate);
            if ASCEND_IS_AIC {
                MultiplyBF16(current, current, Plane(0), m, m, k, !native, native, GetBlockIdx(), cores, true);
            }
            Join();
            SquareWeight::Run(*this, weighted, fp32Square);
            if ASCEND_IS_AIC {
                GM_ADDR left = native ? weighted : current;
                GM_ADDR right = native ? current : weighted;
                GramCube::Run<bfloat16_t, float, true>(left, right, nullptr, k, m, m, false, !native, GetBlockIdx(),
                                                       cores, false);
            }
            if ASCEND_IS_AIV {
                WideUpdate::Consume(current, next, k, m, a, cores, i == 4 ? rawRows : 0, i == 4 ? rawCols : 0);
            }
            FinishVector();
        }
    }

    __aicore__ inline void Self(int slot) { Product<half>(Plane(slot), Plane(slot), m, m, m, false, true, true); }

    __aicore__ inline void FinishVector()
    {
        if ASCEND_IS_AIV {
            PipeBarrier<PIPE_ALL>();
            SyncAll();
            CrossCoreSetFlag<2, PIPE_MTE3>(2);
            CrossCoreWaitFlag(4);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag(2);
            CrossCoreSetFlag<2, PIPE_FIX>(4);
        }
    }

    __aicore__ inline void Linear(int out, float accScale, int left, float weight, int right = 0, float second = 0.f,
                                  int diag = 0)
    {
        if ASCEND_IS_AIV {
            GramVector(Acc(), Plane(left), Plane(right), Plane(out), m, diag, accScale, weight, second, cores * 2);
        }
        FinishVector();
    }

    __aicore__ inline void Join()
    {
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<2, PIPE_FIX>(3);
        }
        if ASCEND_IS_AIV {
            CrossCoreWaitFlag(3);
        }
        FinishVector();
    }

    __aicore__ inline void Packed(int left, int right, int output)
    {
        if ASCEND_IS_AIC {
            const bool square = left == right;
            GramCube::Run<half, half>(Plane(left), Plane(right), Plane(output), m, m, m, false, square, GetBlockIdx(),
                                      cores, square);
        }
        Join();
    }

    __aicore__ inline bool SmallPair()
    {
        constexpr float scale = 4096.f;
        constexpr float squareScale = 1048576.f;
        constexpr float shift = -30.33408884880696f;
        constexpr float gS = -29910.6043f / (2.f * shift);
        constexpr float hS = 376080.200f / (2.f * shift);
        // Keep R available until both polynomials have consumed it.
        Linear(1, squareScale / (scale * scale), 0, 0.f);
        Linear(2, shift / scale, 0, 1.f);
        Self(2);
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), nullptr, nullptr, nullptr, Plane(5), m, gS / (scale * scale),
                       -456.825778f / scale, (5186.53976f - gS) / squareScale, 0.f, 0.f, 0.f, 16.1370024f, cores * 2);
        }
        FinishVector();
        Linear(0, hS / scale, 0, 260.402846f, 1, (-14743.5973f - hS) * scale / squareScale);
        if ASCEND_IS_AIV {
            SmallSpectrum::Reduce<half>(Plane(0), ws, m, k, cores * 2);
        }
        FinishVector();
        return Accepted();
    }

    // Coefficients of the two composed quintics in the five-square basis.
    // Planes 0..5 hold R, B, U, W, T and the running product Q.
    __aicore__ inline bool PolarTail()
    {
        Self(0);
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(1), m, 2.3199485895e-05f,
                       -1.5413070284e-01f, 0.f, 0.f, 0.f, 0.f, 2.5600000000e+02f, cores * 2);
        }
        FinishVector();
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(2), m, 2.3199485895e-05f,
                       -2.0659372657e-01f, 0.f, 0.f, 0.f, 0.f, 4.3027461016e+02f, cores * 2);
        }
        FinishVector();
        Self(2);
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(2), m, 3.9062500000e-03f, 0.f,
                       -4.6343444436e-01f, 0.f, 0.f, 0.f, 0.f, cores * 2);
        }
        FinishVector();
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(3), m, 0.f, 3.3022054851e-02f,
                       1.2500000000e+00f, 1.0000000000e+00f, 0.f, 0.f, -3.6569451104e+02f, cores * 2);
        }
        FinishVector();
        Self(3);
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(3), m, 3.9062500000e-03f, 0.f, 0.f,
                       0.f, 0.f, 0.f, 0.f, cores * 2);
        }
        FinishVector();
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(6), m, 0.f, 7.6036086751e-02f,
                       1.2154331791e+01f, 3.8272199054e+00f, 2.0000000000e+00f, 0.f, -2.5258093099e+02f, cores * 2);
        }
        FinishVector();
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(4), m, 0.f, 4.8589433863e-01f,
                       8.7571094816e+00f, 4.0655573489e+00f, -2.0000000000e+00f, 0.f, -1.6140710241e+03f, cores * 2);
        }
        FinishVector();
        GM_ADDR other = Acc() + 4ULL * m * m;
        if ASCEND_IS_AIC {
            int core = GetBlockIdx();
            GramCube::Run<half>(Plane(6), Plane(6), Acc(), m, m, m, false, true, core, cores, true);
            GramCube::Run<half>(Plane(4), Plane(4), other, m, m, m, false, true, cores - 1 - core, cores, true);
        }
        Join();
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(4), m, 1.1920928955e-07f,
                       -2.0307343301e-04f, 2.3224716797e-03f, -1.7031604754e-03f, -2.9964455775e-05f, 0.f,
                       1.7734604115e+00f, cores * 2, other);
        }
        FinishVector();
        Packed(4, 5, 1);
        return true;
    }

    __aicore__ inline void SixSquares()
    {
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), Plane(4), Plane(1), m, 1.5291373609e-01f,
                       -1.7617204441e+00f, 0.0000000000e+00f, 0.0000000000e+00f, 0.0000000000e+00f, 0.0000000000e+00f,
                       3.3341665987e+00f, cores * 2);
        }
        FinishVector();
        Self(1);
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), Plane(4), Plane(2), m, 4.8875250177e-01f,
                       2.8012231500e+00f, 1.6651596054e+00f, 0.0000000000e+00f, 0.0000000000e+00f, 0.0000000000e+00f,
                       -1.3437077566e+01f, cores * 2);
        }
        FinishVector();
        Self(2);
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), Plane(4), Plane(3), m, 2.3743000681e-01f,
                       -1.5013521374e+01f, -1.3640717389e+01f, 4.1612916163e+00f, 0.0000000000e+00f, 0.0000000000e+00f,
                       5.6354928191e+01f, cores * 2);
        }
        FinishVector();
        Self(3);
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), Plane(4), Plane(4), m, 2.7698632968e-01f,
                       -1.5589743439e+01f, -5.3231979246e+00f, 7.2359343260e+00f, 7.7384299404e+00f, 0.0000000000e+00f,
                       6.5721966774e+01f, cores * 2);
        }
        FinishVector();
        Self(4);
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), Plane(4), Plane(5), m, 7.9936703038e-03f,
                       -1.1240528249e+01f, -3.4821492153e+00f, 5.3238137354e+00f, 7.4970979948e+00f, -9.2784271586e-01f,
                       4.7604268342e+01f, cores * 2);
        }
        FinishVector();
        Self(5);
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), Plane(4), Plane(5), m, 2.1252043654e+00f,
                       2.5775195662e+00f, 3.6352129275e-01f, -5.3196111233e+00f, -2.2147944525e+01f, 3.2244121279e+00f,
                       3.3720056702e+01f, cores * 2);
        }
        FinishVector();
        directSix = true;
    }

    __aicore__ inline bool Pair(bool last)
    {
        constexpr float inv = 1.f / 4096.f;
        const bool tail45 = last && prefixThree;
        if (tail45 && k >= 2 * m)
            return PolarTail();
        const float b0 = tail45 ? -2.174096519f : last ? -2.022579618f : -1.962931329f;
        const float z0 = tail45 ? -.6858093842f : last ? .09782158136f : .2516115834f;
        const float u0 = tail45 ? 3.854363632f : last ? 1.847562219f : 1.432653441f;
        const float u1 = tail45 ? -.4703345115f : last ? -.00956906178f : -.06330838893f;
        const float w0 = tail45 ? 6.316495452f : last ? 1.687170383f : .9042811837f;
        const float z1 = tail45 ? 2.488557798f : last ? -1.781014671f : -.6141899357f;
        const float z2 = tail45 ? 1.371618768f : last ? -.1956431627f : -.5032231669f;
        Self(0);
        if (!last) {
            if ASCEND_IS_AIV {
                SmallSpectrum::Reduce<float>(Acc(), ws, m, k, cores * 2);
            }
            FinishVector();
            const int spectrum = SmallSpectrum::Selected(ws);
            if (spectrum == GramFold::sixRoute) {
                SixSquares();
                return true;
            }
            if (spectrum == GramFold::tripleRoute) {
                prefixThree = true;
                return PrefixThree::Run(*this);
            }
            if (spectrum == GramFold::pairRoute)
                return SmallPair();
            if (!finishFull)
                return false;
        }
        if ASCEND_IS_AIV {
            GramEpilogue::Run<GramEpilogue::SEED, half>(Acc(), Plane(0), Plane(2), Plane(1), m, m, inv, b0, z0,
                                                        cores * 2);
        }
        FinishVector();
        Self(2);
        Linear(2, inv, 2, u0, 1, u1);
        // U feeds two independent consumers. The Vector side constructs Z while Cube squares U.
        if ASCEND_IS_AIC {
            GramCube::Run<half>(Plane(2), Plane(2), Acc(), m, m, m, false, true, GetBlockIdx(), cores, true);
        }
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(2), Plane(1), Plane(0), nullptr, nullptr, Plane(4), m, 0.f, 1.f, z1, z1 * z2, 0.f,
                       0.f, 0.f, cores * 2);
        }
        Join();
        // Plane 6 and 7 form a separate FP32 destination while Vector consumes the previous square.
        if ASCEND_IS_AIC {
            GramCube::Run<half>(Plane(4), Plane(4), Plane(6), m, m, m, false, true, GetBlockIdx(), cores, true);
        }
        if ASCEND_IS_AIV {
            GramVector(Acc(), Plane(2), nullptr, Plane(3), m, 0, inv, w0, 0.f, cores * 2);
        }
        Join();
        const float t0 = tail45 ? 4.776865174f : last ? -2.660496641f : -.8856784775f;
        const float t1 = tail45 ? .200919585f : last ? -.2807388441f : -.8140804187f;
        const float t2 = tail45 ? 1.644682849f : last ? .6940554311f : .003470632059f;
        const float t3 = tail45 ? -2.426109232f : last ? -.2282579268f : .003689871446f;
        const float t4 = tail45 ? -.1361753079f : last ? -.1761983403f : -.1277500337f;
        if ASCEND_IS_AIV {
            PairVector(Plane(6), Plane(4), Plane(3), Plane(2), Plane(1), Plane(0), Plane(4), m, inv * t1, t0 * t1, -t1,
                       t2, t3, t4, 0.f, cores * 2);
        }
        FinishVector();
        Self(4);
        const float f0 = tail45 ? 3.54437804f : last ? .5193610728f : .3321971335f;
        const float f1 = tail45 ? -.2099425608f : last ? .0882101455f : -.004714898948f;
        const float f2 = tail45 ? .4199915531f : last ? -.01717715353f : .0007757734793f;
        const float f3 = tail45 ? -.06992435726f : last ? .001102002218f : .001480077779f;
        const float f4 = tail45 ? -.08267848581f : last ? -.008444802374f : .000025485377f;
        const float gain = tail45 ? 3.046699475f * inv : last ? .01908150047f : .1383499682f;
        const float eye = tail45 ? 8.16061454f : last ? 10.76478442f : 16.1370024f;
        const int factor = last ? 4 : 5;
        if ASCEND_IS_AIV {
            PairVector(Acc(), Plane(4), Plane(3), Plane(2), Plane(1), Plane(0), Plane(factor), m, inv * gain, f0 * gain,
                       f1 * gain, f2 * gain, f3 * gain, f4 * gain, eye, cores * 2);
        }
        FinishVector();
        if (tail45) {
            Packed(4, 5, 1);
            return true;
        }
        if (last) {
            Packed(4, 5, 2);
        }
        Packed(factor, factor, 1);
        Product<half>(Plane(0), Plane(1), m, m, m, false, false, false, Plane(6));
        return Stage<Advance>();
    }

    __aicore__ inline bool Restart()
    {
        Self(0);
        if ASCEND_IS_AIV {
            SmallSpectrum::Reduce<float, true>(Acc(), ws, m, k, cores * 2);
        }
        FinishVector();
        const int choice = SmallSpectrum::Selected(ws);
        if (choice == GramFold::sixRoute) {
            SixSquares();
            if ASCEND_IS_AIC {
                const bool native = m == k;
                GM_ADDR left = native ? Plane(5) : X();
                GM_ADDR right = native ? X() : Plane(5);
                GramCube::Run<half, float, true>(left, right, nullptr, k, m, m, false, !native, GetBlockIdx(), cores,
                                                 false);
            }
            if ASCEND_IS_AIV {
                DirectFinal::Consume(dst, ws, k, m, cores);
            }
            FinishVector();
            return true;
        }
        const int64_t square = Adaptive::Cost(m, m, m, cores, true);
        const int64_t wide = Adaptive::Cost(k, m, m, cores, false);
        const int64_t gram = Adaptive::Cost(m, m, k, cores, true);
        const bool four = choice == GramFold::quadRoute && 4 * (wide + gram) > 14 * square;
        if (four) {
            constexpr float unit = 4096.f * 0.0024f;
            constexpr float basis = 256.f;
            constexpr float gain = 173.711352021f;
            // P0 = unit*u, P1 = basis*t. The first square is already in Acc.
            Linear(1, basis / (unit * unit), 0, 0.f);
            Linear(2, -0.68132685f * basis / (unit * unit), 0, basis / unit);
            Self(2);
            Linear(2, 1.f / basis, 0, 0.f);
            // P2 = basis*w. Round the next base before squaring it.
            if ASCEND_IS_AIV {
                PairVector(Acc(), Plane(0), Plane(1), Plane(2), nullptr, nullptr, Plane(3), m, 0.f, basis / unit,
                           -0.81585394f, -1.01820106f, 0.f, 0.f, 0.f, cores * 2);
            }
            FinishVector();
            Self(3);
            Linear(3, 1.f / basis, 0, 0.f);
            // P3 = basis*y. Preserve it across the final square for the gain.
            if ASCEND_IS_AIV {
                PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(4), m, 0.f, basis / unit,
                           -0.2601805f, -0.19942044f, -2.26937725f, 0.f, 0.f, cores * 2);
            }
            FinishVector();
            Self(4);
            if ASCEND_IS_AIV {
                PairVector(Acc(), Plane(0), Plane(1), Plane(2), Plane(3), nullptr, Plane(5), m,
                           gain * 11.9458365f / (basis * basis), -gain * 10.48578411f / unit,
                           gain * 2.13859181f / basis, gain * 12.8351736f / basis, gain * 33.66141712f / basis, 0.f,
                           gain, cores * 2);
            }
        } else if (choice == GramFold::quadRoute) {
            constexpr float unit = 4096.f * 0.0024f;
            if ASCEND_IS_AIV {
                PairVector(Acc(), Plane(0), nullptr, nullptr, nullptr, nullptr, Plane(5), m,
                           19.61272064f / (unit * unit), -58.68102569f / unit, 0.f, 0.f, 0.f, 0.f, 60.38143558032f,
                           cores * 2);
            }
        } else if (choice == GramFold::tripleRoute || choice == GramFold::broadRoute) {
            const bool broad = choice == GramFold::broadRoute;
            const float unit = 4096.f * (broad ? 0.005f : 0.003f);
            constexpr float basis = 256.f;
            const float p = broad ? 0.3871087429440832f : 0.27336497839097285f;
            const float g1 = broad ? -125.7322623124001f : -75.59255841495956f;
            const float g2 = broad ? 48.509226509191016f : 20.01536305474417f;
            const float g3 = broad ? 62.63295628817925f : 20.62720346892455f;
            // P0 = unit*u, P1 = basis*u^2, P2 = basis*(u-p*u^2).
            Linear(1, basis / (unit * unit), 0, 0.f);
            Linear(2, -p * basis / (unit * unit), 0, basis / unit);
            Self(2);
            if ASCEND_IS_AIV {
                PairVector(Acc(), Plane(0), Plane(1), nullptr, nullptr, nullptr, Plane(5), m, g3 / (basis * basis),
                           g1 / unit, g2 / basis, 0.f, 0.f, 0.f, 60.38143558032f, cores * 2);
            }
        } else {
            return false;
        }
        FinishVector();

        // Native squares use the prefix gain times X. Other matrices store the transpose of X.
        if ASCEND_IS_AIC {
            const bool native = m == k;
            GM_ADDR left = native ? Plane(5) : X();
            GM_ADDR right = native ? X() : Plane(5);
            GramCube::Run<half, float, true>(left, right, nullptr, k, m, m, false, !native, GetBlockIdx(), cores,
                                             false);
        }
        if ASCEND_IS_AIV {
            DirectFinal::Consume(Acc() + 2ULL * m * k, ws, k, m, cores);
        }
        FinishVector();
        FinishRestart(four ? 4 : 3);
        return true;
    }

    __aicore__ inline bool Fast()
    {
        if (!Stage<Convert>() || !Stage<GramZ>())
            return false;
        if (restart)
            return Restart();
        if (!Pair(false))
            return false;
        if (!directSix && !Pair(true))
            return false;
        if (!directSix && !prefixThree) {
            Coefficients(4);
            Self(0);
            Linear(1, c / 16777216.f, 0, b / 4096.f, 0, a, 1);
            Packed(1, 2, 5);
        }
        if ASCEND_IS_AIC {
            GramCube::Run<half, float, true>(X(), Plane(prefixThree ? 1 : 5), nullptr, k, m, m, false, true,
                                             GetBlockIdx(), cores, false);
        }
        if ASCEND_IS_AIV {
            DirectFinal::Consume(dst, ws, k, m, cores);
        }
        FinishVector();
        return true;
    }
};
} // namespace NS

__aicore__ inline void RunMuon(GM_ADDR input, GM_ADDR output, GM_ADDR ws, int batch, int cols, int rows, int cores)
{
    const int m = (cols + 127) / 128 * 128;
    const int k = (rows + 127) / 128 * 128;
    const bool tail = m != cols || k != rows;
    const uint64_t scratch = 16ULL * m * m + 6ULL * m * k + 131072ULL;
    const Adaptive::Plan plan = Adaptive::Select(m, k, cores);
    for (int index = 0; index < batch; ++index) {
        const uint64_t off = 2ULL * index * rows * cols;
        GM_ADDR in = tail ? ws + scratch : input + off;
        GM_ADDR out = tail ? ws + scratch + 2ULL * m * k : output + off;
        NS::Chain chain{in, out, ws, m, k, cores, 0.f, 0.f, 0.f};
        chain.logicalM = cols;
        chain.restart = plan.restart;
        chain.finishFull = plan.finishFull;
        if (tail) {
            if ASCEND_IS_AIV {
                NS::CopyLogical<true>(input + off, in, rows, cols, k, m, cores);
            }
            chain.FinishVector();
        }
        chain.Stage<NS::Norm>();
        const bool success = chain.Fast();
        if (!success) {
            // Crop only the final write. The five rounds still operate on padded panels.
            if (tail) {
                chain.dst = output + off;
                chain.rawRows = rows;
                chain.rawCols = cols;
            }
            chain.ExactFallback();
        }
        if (tail && success) {
            if ASCEND_IS_AIV {
                NS::CopyLogical<false>(output + off, out, rows, cols, k, m, cores);
            }
            chain.FinishVector();
        }
    }
}
