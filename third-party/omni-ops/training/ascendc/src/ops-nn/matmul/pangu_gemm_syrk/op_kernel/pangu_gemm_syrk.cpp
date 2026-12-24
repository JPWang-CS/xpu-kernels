/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "kernel_operator.h"

#if __has_include("arch35/pangu_gemm_syrk_kernel.h")
#include "arch35/pangu_gemm_syrk_kernel.h"
#else
#include "op_kernel/arch35/pangu_gemm_syrk_kernel.h"
#endif

using namespace AscendC;

extern "C" __global__ __aicore__ void pangu_gemm_syrk(GM_ADDR inputMatrix, GM_ADDR residualMatrix, GM_ADDR outputMatrix,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_AIC_ONLY);
    KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(3, KERNEL_TYPE_AIC_ONLY);
    KERNEL_TASK_TYPE(4, KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(PanguGemmSyrkTilingData);
    GET_TILING_DATA_WITH_STRUCT(PanguGemmSyrkTilingData, tilingData, tiling);
    if constexpr (TILING_KEY_IS(1)) {
        if constexpr (std::is_same_v<DTYPE_A, bfloat16_t>) {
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
    } else if constexpr (TILING_KEY_IS(3)) {
        if constexpr (std::is_same_v<DTYPE_A, bfloat16_t>) {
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
    } else if constexpr (TILING_KEY_IS(0)) {
        PanguGemmSyrk::RunKernel<DTYPE_A>(inputMatrix, residualMatrix, outputMatrix, tilingData);
    } else if constexpr (TILING_KEY_IS(2)) {
        if constexpr (std::is_same_v<DTYPE_A, bfloat16_t>) {
            if ASCEND_IS_AIC {
                PanguGemmSyrk::SyrkCubeKernel<bfloat16_t, PanguGemmSyrk::TILE_BF16_256, true, false, true> cubeKernel;
                cubeKernel.Init(inputMatrix, outputMatrix, tilingData, false, false);
                cubeKernel.ProcessHalves();
            }
            if ASCEND_IS_AIV {
                PanguGemmSyrk::StoreResidualHalves(residualMatrix, outputMatrix, tilingData);
            }
        }
    } else if constexpr (TILING_KEY_IS(4)) {
        if constexpr (std::is_same_v<DTYPE_A, bfloat16_t>) {
            if ASCEND_IS_AIC {
                PanguGemmSyrk::SyrkCubeKernel<bfloat16_t, PanguGemmSyrk::TILE_BF16_256, true, true, true> cubeKernel;
                cubeKernel.Init(inputMatrix, outputMatrix, tilingData, false, false);
                cubeKernel.ProcessHalves();
            }
            if ASCEND_IS_AIV {
                PanguGemmSyrk::StoreResidualHalves<true>(residualMatrix, outputMatrix, tilingData);
            }
        }
    }
}
