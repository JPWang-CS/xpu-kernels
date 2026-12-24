/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef XPU_KERNELS_GEMM_SYRK_KERNEL_HPP_
#define XPU_KERNELS_GEMM_SYRK_KERNEL_HPP_

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include <xpu_kernels/gemm_syrk/arch35__pangu_gemm_syrk_kernel.hpp>

#if !defined(XPU_GEMM_SYRK_KERNEL) || !defined(XPU_GEMM_SYRK_TYPE) || !defined(XPU_GEMM_SYRK_MODE)
#error "XPU_GEMM_SYRK_KERNEL, XPU_GEMM_SYRK_TYPE, and XPU_GEMM_SYRK_MODE must be defined"
#endif

using namespace AscendC;

extern "C" __global__ __aicore__ void XPU_GEMM_SYRK_KERNEL(
    GM_ADDR inputMatrix, GM_ADDR residualMatrix, GM_ADDR outputMatrix,
    int32_t batches, int32_t rows, int32_t reduce, int32_t cores,
    int32_t trans, int32_t mirror, int32_t tile, int32_t stride,
    int32_t baseK, int32_t kL1, int32_t isHf32,
    uint32_t assumeSymmetricA, uint32_t roundRobin,
    int32_t sameView, int32_t inplace, float alpha, float beta)
{
#if XPU_GEMM_SYRK_MODE == 1 || XPU_GEMM_SYRK_MODE == 3
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    const PanguGemmSyrkTilingData tilingData{
        batches,
        rows,
        reduce,
        cores,
        trans,
        mirror,
        tile,
        stride,
        baseK,
        kL1,
        isHf32,
        static_cast<uint16_t>(assumeSymmetricA),
        static_cast<uint16_t>(roundRobin),
        sameView,
        inplace,
        alpha,
        beta,
    };

#if XPU_GEMM_SYRK_MODE == 1
    if constexpr (std::is_same_v<XPU_GEMM_SYRK_TYPE, bfloat16_t>) {
        if ASCEND_IS_AIC {
            if (tilingData.tile == PanguGemmSyrk::TILE_BF16_160) {
                PanguGemmSyrk::SingleWaveGram gram;
                gram.Run(inputMatrix, outputMatrix, tilingData);
            } else if (tilingData.tile == PanguGemmSyrk::TILE_BF16_256) {
                PanguGemmSyrk::RunCube<bfloat16_t, PanguGemmSyrk::TILE_BF16_256, false, false>(
                    inputMatrix, residualMatrix, outputMatrix, tilingData);
            }
        }
    }
#elif XPU_GEMM_SYRK_MODE == 3
    if constexpr (std::is_same_v<XPU_GEMM_SYRK_TYPE, bfloat16_t>) {
        if ASCEND_IS_AIC {
            if (tilingData.tile == PanguGemmSyrk::TILE_BF16_176 ||
                tilingData.tile == PanguGemmSyrk::TILE_BF16_192 ||
                tilingData.tile == PanguGemmSyrk::TILE_BF16_208 ||
                tilingData.tile == PanguGemmSyrk::TILE_BF16_224 ||
                tilingData.tile == PanguGemmSyrk::TILE_BF16_240) {
                // The ordinary Gram path sizes queues and addresses with the selected width.
                constexpr bool runtimeTile = true;
                PanguGemmSyrk::RunCube<bfloat16_t, PanguGemmSyrk::TILE_BF16_240, false, false, runtimeTile>(
                    inputMatrix, residualMatrix, outputMatrix, tilingData);
            }
        }
    }
#elif XPU_GEMM_SYRK_MODE == 0
    PanguGemmSyrk::RunKernel<XPU_GEMM_SYRK_TYPE>(inputMatrix, residualMatrix, outputMatrix, tilingData);
#elif XPU_GEMM_SYRK_MODE == 2
    if constexpr (std::is_same_v<XPU_GEMM_SYRK_TYPE, bfloat16_t>) {
        if ASCEND_IS_AIC {
            PanguGemmSyrk::SyrkCubeKernel<bfloat16_t, PanguGemmSyrk::TILE_BF16_256, true, false, true> cubeKernel;
            cubeKernel.Init(inputMatrix, outputMatrix, tilingData, false, false);
            cubeKernel.ProcessHalves();
        }
        if ASCEND_IS_AIV {
            PanguGemmSyrk::StoreResidualHalves(residualMatrix, outputMatrix, tilingData);
        }
    }
#elif XPU_GEMM_SYRK_MODE == 4
    if constexpr (std::is_same_v<XPU_GEMM_SYRK_TYPE, bfloat16_t>) {
        if ASCEND_IS_AIC {
            PanguGemmSyrk::SyrkCubeKernel<bfloat16_t, PanguGemmSyrk::TILE_BF16_256, true, true, true> cubeKernel;
            cubeKernel.Init(inputMatrix, outputMatrix, tilingData, false, false);
            cubeKernel.ProcessHalves();
        }
        if ASCEND_IS_AIV {
            PanguGemmSyrk::StoreResidualHalves<true>(residualMatrix, outputMatrix, tilingData);
        }
    }
#else
#error "Unsupported XPU_GEMM_SYRK_MODE"
#endif
}

#endif // XPU_KERNELS_GEMM_SYRK_KERNEL_HPP_
