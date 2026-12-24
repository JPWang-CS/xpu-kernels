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
// Fold the 64 worker contributions for each FP32 post-gamma channel in UB.
__aicore__ inline void ReducePostGamma(__ubuf__ float* values)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> sum, carry, partial, partialCarry;
        for (uint16_t col = 0; col < 128; col += 64) {
            Reg::Duplicate(sum, 0.f, all);
            Reg::Duplicate(carry, 0.f, all);
            for (uint16_t worker = 0; worker < 64; ++worker) {
                Reg::LoadAlign(partial, values + worker * 128 + col);
                Reg::LoadAlign(partialCarry, values + (64 + worker) * 128 + col);
                EngramRms::AddCompensatedRegisters(sum, carry, partial, partialCarry, all);
            }
            Reg::Sub(sum, sum, carry, all);
            Reg::StoreAlign(values + col, sum, all);
        }
    }
}

__aicore__ inline void Finish(const Args& a, uint32_t worker)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> tree, store;
    constexpr uint32_t width = 128;
    pipe.InitBuffer(tree, 2 * 64 * width * sizeof(float));
    pipe.InitBuffer(store, width * 2);
    auto tmp = tree.Get<float>();
    auto bf = store.Get<bfloat16_t>();
    GlobalTensor<float> partial, fpOut;
    GlobalTensor<bfloat16_t> bfOut;
    partial.SetGlobalBuffer((__gm__ float*)a.partial);
    uint32_t total = ((a.flags & 1U) ? 13U : 9U) * a.h;
    DataCopyParams gather{64, 16, static_cast<uint16_t>((14 * a.h - width) / 8), 0};
    for (uint32_t start = worker * width; start < total; start += 64 * width) {
        const uint32_t plane = start / a.h;
        const bool hasCarry = plane == 8 && (a.flags & 2U) && 62U * a.h <= 61888 * 4;
        DataCopy(tmp, partial[start], gather);
        if (hasCarry) {
            DataCopy(tmp[64 * width], partial[start + (13 - 8) * a.h], gather);
        }
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if (hasCarry) {
            ReducePostGamma((__ubuf__ float*)tmp.GetPhyAddr());
        } else {
            for (uint32_t n = 32 * width; n >= width; n >>= 1) {
                Add(tmp, tmp, tmp[n], n);
                PipeBarrier<PIPE_V>();
            }
        }
        if (plane >= 9 || (plane == 8 && (a.flags & 2U))) {
            fpOut.SetGlobalBuffer((__gm__ float*)(plane == 8 ? a.dpg : a.dbg));
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(fpOut[start - (plane == 8 ? 8 : 9) * a.h], tmp, width);
        } else {
            bfOut.SetGlobalBuffer((__gm__ bfloat16_t*)(plane < 4 ? a.dkg : (plane < 8 ? a.dqg : a.dpg)));
            Cast(bf, tmp, RoundMode::CAST_RINT, width);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(bfOut[start - (plane / 4) * 4 * a.h], bf, width);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
