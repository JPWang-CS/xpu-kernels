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

#include <cstdint>

#include "kernel_operator.h"
#include <xpu_kernels/engram_mhc/engram_mhc_workspace.hpp>

#define XPU_ENGRAM_MHC_MODE_DYNAMIC_PANEL 0
#define XPU_ENGRAM_MHC_MODE_BF16_PANELS 1
#define XPU_ENGRAM_MHC_MODE_DYNAMIC_WAVE 2
#define XPU_ENGRAM_MHC_MODE_FP8_PANELS 4
#define XPU_ENGRAM_MHC_MODE_FP8_WAVES 5

#ifndef XPU_ENGRAM_MHC_KERNEL
#error "XPU_ENGRAM_MHC_KERNEL must be defined"
#endif
#ifndef XPU_ENGRAM_MHC_MODE
#error "XPU_ENGRAM_MHC_MODE must be defined"
#endif
#ifndef XPU_ENGRAM_MHC_FP8_INPUT
#error "XPU_ENGRAM_MHC_FP8_INPUT must be defined"
#endif
#ifndef XPU_ENGRAM_MHC_HAS_BLOCK_NORM
#error "XPU_ENGRAM_MHC_HAS_BLOCK_NORM must be defined"
#endif

#if XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_BF16_PANELS
#include <xpu_kernels/engram_mhc/bf16__panels__workspace_layout.hpp>
#include <xpu_kernels/engram_mhc/bf16__panels__residual_update.hpp>
#include <xpu_kernels/engram_mhc/bf16__panels__panel_schedule.hpp>
#elif XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_DYNAMIC_PANEL
#include <xpu_kernels/engram_mhc/dynamic_key__block_norm__workspace_layout.hpp>
#include <xpu_kernels/engram_mhc/dynamic_key__block_norm__projection.hpp>
#include <xpu_kernels/engram_mhc/dynamic_key__block_norm__residual_update.hpp>
#elif XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_DYNAMIC_WAVE
#include <xpu_kernels/engram_mhc/dynamic_key__direct__workspace_layout.hpp>
#include <xpu_kernels/engram_mhc/dynamic_key__direct__projection.hpp>
#include <xpu_kernels/engram_mhc/dynamic_key__direct__residual_update.hpp>
#elif XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_FP8_PANELS
#include <xpu_kernels/engram_mhc/fp8__panels__workspace_layout.hpp>
#include <xpu_kernels/engram_mhc/fp8__panels__residual_update.hpp>
#include <xpu_kernels/engram_mhc/fp8__panels__panel_schedule.hpp>
#elif XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_FP8_WAVES
#include <xpu_kernels/engram_mhc/fp8__waves__workspace_layout.hpp>
#include <xpu_kernels/engram_mhc/fp8__waves__projection.hpp>
#include <xpu_kernels/engram_mhc/fp8__waves__residual_update.hpp>
#else
#error "Unsupported XPU_ENGRAM_MHC_MODE"
#endif

using namespace AscendC;

namespace {

constexpr uint32_t kDynamicPanel = XPU_ENGRAM_MHC_MODE_DYNAMIC_PANEL;
constexpr uint32_t kBf16Panels = XPU_ENGRAM_MHC_MODE_BF16_PANELS;
constexpr uint32_t kDynamicWave = XPU_ENGRAM_MHC_MODE_DYNAMIC_WAVE;
constexpr uint32_t kFp8Panels = XPU_ENGRAM_MHC_MODE_FP8_PANELS;
constexpr uint32_t kFp8Waves = XPU_ENGRAM_MHC_MODE_FP8_WAVES;

__aicore__ inline GM_ADDR ByteOffset(GM_ADDR base, uint64_t bytes)
{
    return base + bytes;
}

template <uint32_t MODE, bool FP8_INPUT, bool HAS_BLOCK_NORM>
__aicore__ inline void PanguEngramMhcKernel(
    GM_ADDR residualIn, GM_ADDR hOut, GM_ADDR hPost, GM_ADDR hRes, GM_ADDR memory, GM_ADDR keyWeights,
    GM_ADDR valueWeights, GM_ADDR keyGamma, GM_ADDR queryGamma, GM_ADDR postGamma, GM_ADDR blockPostGamma,
    GM_ADDR residualOut, GM_ADDR workspace, uint64_t rows, uint32_t h, uint32_t blocks
)
{
    static_assert(
        FP8_INPUT == (MODE == kFp8Panels || MODE == kFp8Waves),
        "PanguEngramMhc template key and input dtype disagree"
    );
    constexpr float kEpsilon = 1.0e-6F;
    if (blocks == 0U) {
        return;
    }

#if XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_BF16_PANELS
    const auto variant = Bf16Panels::MakeWorkspaceLayout(rows, h);
    EngramWorkspace::InitializeSignals<true, false>(workspace, variant);
#if defined(__DAV_CUBE__)
    Bf16Panels::FourRegionCube(
        memory, keyWeights, valueWeights, ByteOffset(workspace, variant.keyCache),
        ByteOffset(workspace, variant.sharedValue), ByteOffset(workspace, variant.control),
        static_cast<uint32_t>(rows), h
    );
#elif defined(__DAV_VEC__)
    Bf16Panels::ResidualVector<HAS_BLOCK_NORM>(
        residualIn, hOut, hPost, hRes, blockPostGamma, keyGamma,
        queryGamma, postGamma, residualOut, workspace, ByteOffset(workspace, variant.control), rows, h, kEpsilon
    );
#endif
#elif XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_FP8_PANELS
    const auto variant = Fp8Panels::MakeWorkspaceLayout(rows, h);
    EngramWorkspace::InitializeSignals<true, false>(workspace, variant);
#if defined(__DAV_CUBE__)
    Fp8Panels::FourRegionCube(
        memory, keyWeights, valueWeights, ByteOffset(workspace, variant.keyCache),
        ByteOffset(workspace, variant.sharedValue), ByteOffset(workspace, variant.control),
        static_cast<uint32_t>(rows), h
    );
#elif defined(__DAV_VEC__)
    Fp8Panels::ResidualVector<HAS_BLOCK_NORM>(
        residualIn, hOut, hPost, hRes, blockPostGamma, keyGamma,
        queryGamma, postGamma, residualOut, workspace, ByteOffset(workspace, variant.control), rows, h, kEpsilon
    );
#endif
#elif XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_DYNAMIC_PANEL
    const auto variant = DynamicPanel::MakeWorkspaceLayout(rows, h);
    EngramWorkspace::InitializeSignals<false, true>(workspace, variant);
#if defined(__DAV_CUBE__)
    DynamicPanel::ComputeProjections(
        memory, keyWeights, valueWeights, ByteOffset(workspace, variant.sharedValue),
        ByteOffset(workspace, variant.quantMemory), ByteOffset(workspace, variant.quantWeights),
        ByteOffset(workspace, variant.control), rows, h, blocks
    );
#elif defined(__DAV_VEC__)
    DynamicPanel::UpdateResidual<HAS_BLOCK_NORM>(
        residualIn, hOut, hPost, hRes, keyGamma, queryGamma, postGamma, blockPostGamma,
        ByteOffset(workspace, variant.sharedValue),
        residualOut, memory, keyWeights, workspace, ByteOffset(workspace, variant.control), rows, h, blocks,
        kEpsilon
    );
#endif
#elif XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_DYNAMIC_WAVE
    const auto variant = DynamicWave::MakeWorkspaceLayout(rows, h);
    EngramWorkspace::InitializeSignals<false, true>(workspace, variant);
#if defined(__DAV_CUBE__)
    DynamicWave::ComputeProjections(
        memory, keyWeights, valueWeights, ByteOffset(workspace, variant.sharedValue),
        ByteOffset(workspace, variant.quantMemory), ByteOffset(workspace, variant.quantWeights),
        ByteOffset(workspace, variant.control), rows, h, blocks
    );
#elif defined(__DAV_VEC__)
    DynamicWave::UpdateResidual<HAS_BLOCK_NORM>(
        residualIn, hOut, hPost, hRes, keyGamma, queryGamma, postGamma, blockPostGamma,
        ByteOffset(workspace, variant.sharedValue),
        residualOut, memory, keyWeights, workspace, ByteOffset(workspace, variant.control), rows, h, blocks,
        kEpsilon
    );
#endif
#elif XPU_ENGRAM_MHC_MODE == XPU_ENGRAM_MHC_MODE_FP8_WAVES
    const auto variant = Fp8Waves::MakeWorkspaceLayout(rows, h);
    EngramWorkspace::InitializeSignals<false, false>(workspace, variant);
#if defined(__DAV_CUBE__)
    Fp8Waves::ComputeProjections(
        ByteOffset(workspace, variant.sharedValue), memory, keyWeights, valueWeights, rows, h, blocks
    );
#elif defined(__DAV_VEC__)
    Fp8Waves::UpdateResidual<HAS_BLOCK_NORM>(
        residualIn, hOut, hPost, hRes, keyGamma, queryGamma, postGamma, blockPostGamma,
        ByteOffset(workspace, variant.sharedValue),
        residualOut, workspace, rows, h, blocks, kEpsilon
    );
#endif
#endif
}

} // namespace

extern "C" __global__ __aicore__ void XPU_ENGRAM_MHC_KERNEL(
    GM_ADDR residualIn, GM_ADDR hOut, GM_ADDR hPost, GM_ADDR hRes, GM_ADDR memory, GM_ADDR keyWeights,
    GM_ADDR valueWeights, GM_ADDR keyGamma, GM_ADDR queryGamma, GM_ADDR postGamma, GM_ADDR blockPostGamma,
    GM_ADDR residualOut, GM_ADDR workspace, uint32_t rows, uint32_t hidden, uint32_t blockDim
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    PanguEngramMhcKernel<
        static_cast<uint32_t>(XPU_ENGRAM_MHC_MODE),
        (XPU_ENGRAM_MHC_FP8_INPUT) != 0,
        (XPU_ENGRAM_MHC_HAS_BLOCK_NORM) != 0>(
        residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma,
        blockPostGamma, residualOut, workspace, static_cast<uint64_t>(rows), hidden, blockDim
    );
}
