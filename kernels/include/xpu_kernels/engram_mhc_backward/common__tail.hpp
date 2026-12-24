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
// One token has four residual inputs plus h_out. Each input contributes to four output streams.
namespace MixGrad {
constexpr uint16_t streams = 4;
constexpr uint16_t inputRows = streams + 1;
constexpr uint16_t residualWeights = streams * streams;
constexpr uint16_t coefficients = inputRows * streams;
using Vector = Reg::RegTensor<float>;

// Keep register indices constant on the vector unit, including the last row for h_post.
template <uint16_t index = 0>
__simd_callee__ static inline __attribute__((always_inline)) void Clear(
    Vector (&gradWeights)[coefficients], Reg::MaskReg& mask)
{
    Reg::Duplicate(gradWeights[index], 0.f, mask);
    if constexpr (index + 1 < coefficients) {
        Clear<index + 1>(gradWeights, mask);
    }
}

template <uint16_t index = 0>
__simd_callee__ static inline __attribute__((always_inline)) void Accumulate(
    Vector (&gradWeights)[coefficients], Vector (&inputs)[inputRows], Vector (&gradMixed)[streams],
    Reg::MaskReg& mask)
{
    constexpr uint16_t src = index / streams;
    constexpr uint16_t dst = index % streams;
    Vector product;
    Reg::Mul(product, inputs[src], gradMixed[dst], mask);
    Reg::Add(gradWeights[index], gradWeights[index], product, mask);
    if constexpr (index + 1 < coefficients) {
        Accumulate<index + 1>(gradWeights, inputs, gradMixed, mask);
    }
}

template <uint16_t index = 0>
__simd_callee__ static inline __attribute__((always_inline)) void Store(
    __ubuf__ float* output, Vector (&gradWeights)[coefficients], Reg::MaskReg& mask)
{
    Vector total;
    Reg::ReduceSum(total, gradWeights[index], mask);
    Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(output + index, total, mask);
    if constexpr (index + 1 < coefficients) {
        Store<index + 1>(output, gradWeights, mask);
    }
}
} // namespace MixGrad

// UB is reused between the normalization pass and the four-stream matrix VJP.
__aicore__ inline void Tail(const Args& a, uint32_t worker)
{
    using namespace bgv;
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, 248 * 1024);
    auto b = arena.Get<BF>();
    auto f = arena.Get<float>();
    auto bp = (__ubuf__ BF*)b.GetPhyAddr();
    auto fp = (__ubuf__ float*)f.GetPhyAddr();
    using namespace MixGrad;
    constexpr uint16_t lanes = 64;
    // BF16 offsets count hidden rows. FP32 offsets count individual coefficients.
    constexpr uint32_t residualOffset = streams;
    constexpr uint32_t gradInputOffset = residualOffset + inputRows;
    constexpr uint32_t hResOffset = 62000;
    constexpr uint32_t hPostOffset = hResOffset + residualWeights;
    constexpr uint32_t gradHResOffset = hResOffset + 32;
    constexpr uint32_t gradHPostOffset = gradHResOffset + residualWeights;
    auto stat = fp + hResOffset;
    const uint32_t h = a.h;
    const bool keep = 14 * h <= 61952;
    const uint32_t chunk = keep ? 4 * h : h;
    const uint32_t p0 = 2 * h, p1 = p0 + chunk, p2 = p1 + chunk;
    const float scale = 0.25f / h;
    // Four non-overlapping FP32 vectors survive the H-sized chunks of one 4H row.
    constexpr uint32_t squareOffset = lanes;
    constexpr uint32_t dotOffset = squareOffset + lanes;
    constexpr uint32_t carryOffset = dotOffset + lanes;
    constexpr uint32_t ordinaryOffset = carryOffset + lanes;
    static_assert((hResOffset + ordinaryOffset + lanes) * sizeof(float) <= 248 * 1024);
    GlobalTensor<BF> gx, go, dy, dx, dho;
    GlobalTensor<float> hp, hr, gm, bg, part, dhp, dhr;
    gx.SetGlobalBuffer((__gm__ BF*)a.x);
    go.SetGlobalBuffer((__gm__ BF*)a.ho);
    dy.SetGlobalBuffer((__gm__ BF*)a.dhidden);
    dx.SetGlobalBuffer((__gm__ BF*)a.dx);
    dho.SetGlobalBuffer((__gm__ BF*)a.dho);
    hp.SetGlobalBuffer((__gm__ float*)a.hp);
    hr.SetGlobalBuffer((__gm__ float*)a.hr);
    gm.SetGlobalBuffer((__gm__ float*)a.mixed);
    bg.SetGlobalBuffer((__gm__ float*)a.bg);
    part.SetGlobalBuffer((__gm__ float*)a.partial + (worker * 14 + 9) * h);
    dhp.SetGlobalBuffer((__gm__ float*)a.dhp);
    dhr.SetGlobalBuffer((__gm__ float*)a.dhr);
    if (a.flags & 1U) {
        Duplicate(f[p2], 0.f, chunk);
        Out();
        if (!keep) {
            for (uint32_t s = 0; s < 4; s++)
                DataCopy(part[s * h], f[p2], h);
        }
        PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t row = worker; row < a.t; row += 64) {
        const uint32_t start = row * 4 * h;
        DataCopy(b, dy[start], 4 * h);
        DataCopy(f[hResOffset], hr[row * residualWeights], residualWeights);
        DataCopyPad(
            f[hPostOffset], hp[row * streams], DataCopyExtParams{1U, streams * sizeof(float), 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0, 0, 0}
        );
        if (a.flags & 1U) {
            Duplicate(f[hResOffset + squareOffset], 0.f, 4 * lanes);
            for (uint32_t off = 0; off < 4 * h; off += chunk) {
                DataCopy(f[p0], gm[start + off], chunk);
                DataCopy(f[p1], bg[off], chunk);
                In();
                __VEC_SCOPE__
                {
                    Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<BF> br;
                    Reg::RegTensor<float> u, v, y, sq, dot, tmp;
                    Reg::RegTensor<float> carry, ordinary;
                    Reg::LoadAlign(sq, stat + squareOffset);
                    Reg::LoadAlign(carry, stat + carryOffset);
                    Reg::LoadAlign(ordinary, stat + ordinaryOffset);
                    Reg::LoadAlign(dot, stat + dotOffset);
                    for (uint16_t j = 0; j < static_cast<uint16_t>(chunk / 64); j++) {
                        uint32_t i = j * 64;
                        Reg::LoadAlign(u, fp + p0 + i);
                        Reg::LoadAlign(v, fp + p1 + i);
                        GB_READ(y, bp + off + i);
                        Reg::Mul(tmp, u, u, all);
                        EngramRms::Accumulate(sq, carry, ordinary, tmp, all);
                        Reg::Mul(y, y, v, all);
                        Reg::Mul(y, y, u, all);
                        Reg::Add(dot, dot, y, all);
                    }
                    Reg::StoreAlign(stat + squareOffset, sq, all);
                    Reg::StoreAlign(stat + carryOffset, carry, all);
                    Reg::StoreAlign(stat + ordinaryOffset, ordinary, all);
                    Reg::StoreAlign(stat + dotOffset, dot, all);
                }
                PipeBarrier<PIPE_ALL>();
            }
            for (uint32_t off = 0; off < 4 * h; off += chunk) {
                if (!keep) {
                    DataCopy(f[p0], gm[start + off], chunk);
                    DataCopy(f[p1], bg[off], chunk);
                    DataCopy(f[p2], part[off], chunk);
                    In();
                }
                __VEC_SCOPE__
                {
                    Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<BF> br;
                    Reg::RegTensor<float> u, v, y, sq, dot, tmp, inv, w;
                    Reg::RegTensor<float> carry, ordinary;
                    Reg::LoadAlign(sq, stat + squareOffset);
                    Reg::LoadAlign(carry, stat + carryOffset);
                    Reg::LoadAlign(ordinary, stat + ordinaryOffset);
                    Reg::LoadAlign(dot, stat + dotOffset);
                    EngramRms::Finish(sq, carry, ordinary, inv, 4.f * h, 1.e-6f, all);
                    Reg::ReduceSum(tmp, dot, all);
                    Reg::Duplicate(tmp, tmp, all);
                    Reg::Muls(tmp, tmp, scale, all);
                    Reg::Mul(dot, tmp, inv, all);
                    for (uint16_t j = 0; j < static_cast<uint16_t>(chunk / 64); j++) {
                        uint32_t i = j * 64;
                        Reg::LoadAlign(u, fp + p0 + i);
                        Reg::LoadAlign(v, fp + p1 + i);
                        GB_READ(y, bp + off + i);
                        Reg::Mul(u, u, inv, all);
                        Reg::LoadAlign(w, fp + p2 + i);
                        Reg::Mul(tmp, u, y, all);
                        Reg::Add(w, w, tmp, all);
                        Reg::StoreAlign(fp + p2 + i, w, all);
                        Reg::Mul(tmp, u, dot, all);
                        Reg::Mul(y, y, v, all);
                        Reg::Sub(y, y, tmp, all);
                        Reg::Mul(y, y, inv, all);
                        GB_WRITE(bp + off + i, y);
                    }
                }
                if (!keep) {
                    Out();
                    DataCopy(part[off], f[p2], chunk);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        DataCopy(b[residualOffset * h], gx[start], streams * h);
        DataCopy(b[(residualOffset + streams) * h], go[row * h], h);
        In();
        // MhcPost mixes four residual rows and one h_out row into four output streams.
        // For one token, gradWeights = inputs @ gradMixed.T and gradInputs = weights @ gradMixed.
        __VEC_SCOPE__
        {
            Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::RegTensor<BF> br;
            Reg::RegTensor<float> inputs[inputRows], gradMixed[streams];
            Reg::RegTensor<float> gradWeights[coefficients];
            Reg::RegTensor<float> weight, gradInput, product;

            MixGrad::Clear(gradWeights, all);
            for (uint16_t block = 0; block < static_cast<uint16_t>(h / lanes); ++block) {
                const uint32_t col = block * lanes;
#pragma unroll
                for (uint16_t stream = 0; stream < streams; ++stream) {
                    GB_READ(gradMixed[stream], bp + stream * h + col);
                    GB_READ(inputs[stream], bp + (residualOffset + stream) * h + col);
                }
                GB_READ(inputs[streams], bp + (residualOffset + streams) * h + col);

                // Rows 0..3 accumulate grad_h_res. The last row accumulates grad_h_post.
                MixGrad::Accumulate(gradWeights, inputs, gradMixed, all);

                // Each input receives a weighted sum of all four output gradients.
#pragma unroll
                for (uint16_t src = 0; src < inputRows; ++src) {
                    const auto weights = stat + src * streams;
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight, weights);
                    Reg::Mul(gradInput, gradMixed[0], weight, all);
#pragma unroll
                    for (uint16_t dst = 1; dst < streams; ++dst) {
                        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight, weights + dst);
                        Reg::Mul(product, gradMixed[dst], weight, all);
                        Reg::Add(gradInput, gradInput, product, all);
                    }
                    GB_WRITE(bp + (gradInputOffset + src) * h + col, gradInput);
                }
            }

            // One FP32 dot product per mixing coefficient.
            MixGrad::Store(fp + gradHResOffset, gradWeights, all);
        }
        Out();
        DataCopy(dx[start], b[gradInputOffset * h], streams * h);
        DataCopy(dho[row * h], b[(gradInputOffset + streams) * h], h);
        DataCopy(dhr[row * residualWeights], f[gradHResOffset], residualWeights);
        DataCopyPad(dhp[row * streams], f[gradHPostOffset],
                    DataCopyExtParams{1U, streams * sizeof(float), 0U, 0U, 0U});
        PipeBarrier<PIPE_ALL>();
    }
    if ((a.flags & 1U) && keep) {
        Out();
        DataCopy(part, f[p2], 4 * h);
        PipeBarrier<PIPE_ALL>();
    }
}
