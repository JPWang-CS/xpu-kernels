/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__epilogue__block__block_epilogue_gelu_tanh_mx_quant.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__gemm__block__block_mmad_qgmm_mx.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__gemm__block__block_scheduler_gmm_swat_with_tail_split.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__gemm__kernel__kernel_qgmm_mx_activation_quant.hpp>
#include <xpu_kernels/grouped_matmul_activation_quant/blaze__gemm__policy__dispatch_policy.hpp>

namespace GroupedMatmulActivationQuant {

constexpr uint32_t FLOAT_OVERFLOW_MODE_CTRL = 60U;
constexpr int64_t DEFAULT_PROBLEM_SHAPE_VALUE = 1;
constexpr uint32_t MX_SCALE_ALG_OCP = 0U;
constexpr float MX_DEFAULT_DST_TYPE_MAX = 0.0f;
constexpr uint8_t GROUP_LIST_TYPE_OFFSET = 0U;

__aicore__ inline void GmmActivationMxQuantMxfp8(
    GM_ADDR x,
    GM_ADDR groupList,
    GM_ADDR weight,
    GM_ADDR weightScale,
    GM_ADDR xScale,
    GM_ADDR y,
    GM_ADDR yScale,
    uint32_t groupNum,
    int64_t m,
    int64_t n,
    int64_t k,
    uint32_t baseM,
    uint32_t baseN,
    uint32_t baseK,
    uint32_t kAL1,
    uint32_t kBL1,
    uint32_t scaleKAL1,
    uint32_t scaleKBL1,
    uint32_t dbL0C)
{
    using AType = AscendC::fp8_e4m3fn_t;
    using BType = AscendC::fp8_e4m3fn_t;
    using OutputType = AscendC::fp8_e4m3fn_t;
    using MmadCType = float;
    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = asc::te::nz_layout_ptn;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using BiasType = float;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockMmadPolicy =
        Blaze::Gemm::GroupedMatmulWithScaleMx<0, false, Blaze::Gemm::KernelGroupedMmadWithScaleMxActivationQuant>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        BlockMmadPolicy, AType, LayoutA, BType, LayoutB, MmadCType, LayoutC, BiasType, LayoutC>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueGeluTanhMxQuant<OutputType, MmadCType>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
    using QGmmKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename QGmmKernel::Params;
    using GMMTiling = typename QGmmKernel::GMMTiling;

    GMMTiling gmmParams{
        groupNum,
        m,
        n,
        k,
        baseM,
        baseN,
        baseK,
        kAL1,
        kBL1,
        scaleKAL1,
        scaleKBL1,
        static_cast<uint8_t>(0),
        static_cast<uint8_t>(dbL0C),
        static_cast<uint8_t>(Blaze::Gemm::DOUBLE_BUFFER_COUNT),
        static_cast<int8_t>(0),
        GROUP_LIST_TYPE_OFFSET,
        static_cast<uint8_t>(1)};

    Params params = {
        {DEFAULT_PROBLEM_SHAPE_VALUE, DEFAULT_PROBLEM_SHAPE_VALUE, DEFAULT_PROBLEM_SHAPE_VALUE,
         DEFAULT_PROBLEM_SHAPE_VALUE},
        {x, weight, y, nullptr, xScale, weightScale},
        {y, yScale, baseM, baseN, MX_SCALE_ALG_OCP, MX_DEFAULT_DST_TYPE_MAX},
        groupList,
        gmmParams};

    QGmmKernel op;
    op(params);
}

} // namespace GroupedMatmulActivationQuant

#ifndef XPU_GMMAQ_KERNEL
#define XPU_GMMAQ_KERNEL xpu_grouped_matmul_activation_quant_mxfp8
#endif

extern "C" __global__ __aicore__ void XPU_GMMAQ_KERNEL(
    GM_ADDR x,
    GM_ADDR groupList,
    GM_ADDR weight,
    GM_ADDR weightScale,
    GM_ADDR xScale,
    GM_ADDR y,
    GM_ADDR yScale,
    uint32_t groupNum,
    int64_t m,
    int64_t n,
    int64_t k,
    uint32_t baseM,
    uint32_t baseN,
    uint32_t baseK,
    uint32_t kAL1,
    uint32_t kBL1,
    uint32_t scaleKAL1,
    uint32_t scaleKBL1,
    uint32_t dbL0C)
{
    AscendC::TPipe tPipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<
        GroupedMatmulActivationQuant::FLOAT_OVERFLOW_MODE_CTRL,
        GroupedMatmulActivationQuant::FLOAT_OVERFLOW_MODE_CTRL>();
    AscendC::SetCtrlSpr<
        GroupedMatmulActivationQuant::FLOAT_OVERFLOW_MODE_CTRL,
        GroupedMatmulActivationQuant::FLOAT_OVERFLOW_MODE_CTRL>(0);
    GroupedMatmulActivationQuant::GmmActivationMxQuantMxfp8(
        x, groupList, weight, weightScale, xScale, y, yScale,
        groupNum, m, n, k, baseM, baseN, baseK, kAL1, kBL1, scaleKAL1, scaleKBL1, dbL0C);
    AscendC::SetCtrlSpr<
        GroupedMatmulActivationQuant::FLOAT_OVERFLOW_MODE_CTRL,
        GroupedMatmulActivationQuant::FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
}
