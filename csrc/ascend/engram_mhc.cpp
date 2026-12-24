/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// NPU-only DeepJIT host adapter for the CANN-licensed Engram mHC forward kernel.
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include "resident_launch.h"

namespace {

using Runtime = deep_jit::Runtime<deep_jit::Ascend>;

Runtime& engram_mhc_runtime()
{
    static auto runtime = [] {
        const char* value = std::getenv("XPU_KERNELS_ROOT");
        TORCH_CHECK(value, "XPU_KERNELS_ROOT must identify native resources");
        const auto root = std::filesystem::absolute(value).lexically_normal();
        return deep_jit::create_lazy_jit<deep_jit::Ascend>(deep_jit::Config(
            root, "XPU_KERNELS", "engram-mhc", {root / "kernels" / "include"}, {"xpu_kernels/"}));
    }();
    return *runtime.get();
}

constexpr uint32_t kMinRows = 1024U;
constexpr uint32_t kMaxRows = 8192U;
constexpr uint32_t kRowsAlignment = 256U;
constexpr uint32_t kWaveRowAlignment = 1024U;
constexpr uint32_t kHeadCount = 4U;
constexpr uint32_t kPanelHidden = 3584U;
constexpr uint32_t kPanelMemoryWidth = 3840U;
constexpr uint32_t kWaveHidden = 7168U;
constexpr uint32_t kWaveMemoryWidth = 6144U;
constexpr uint32_t kAicCount = 32U;

constexpr uint32_t kControlWords = 32U;
constexpr uint32_t kFlagWords = 64U;
constexpr uint32_t kFlagStride = 64U * kFlagWords;
constexpr uint32_t kWaveSlots = 4U;
constexpr uint32_t kMaxCores = 32U;
constexpr uint32_t kMaxLanes = 2U * kMaxCores;

enum class Route : uint32_t {
    kDynamicPanel = 0U,
    kBf16Panels = 1U,
    kDynamicWave = 2U,
    kFp8Panels = 4U,
    kFp8Waves = 5U,
    kInvalid = UINT32_MAX,
};

constexpr uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0U ? 0U : (value + divisor - 1U) / divisor;
}

constexpr uint32_t GroupCount(uint32_t rows)
{
    return static_cast<uint32_t>(CeilDiv(rows, 256U));
}

constexpr uint32_t DynamicTileRows(uint32_t rows)
{
    return GroupCount(rows) < 8U ? 128U : 256U;
}

constexpr uint32_t DynamicTeamWidth(uint32_t rows)
{
    return GroupCount(rows) <= 12U ? 4U : 2U;
}

constexpr uint32_t ActiveAicCount(uint32_t rows, uint32_t teamWidth)
{
    const uint32_t groups = static_cast<uint32_t>(CeilDiv(rows, DynamicTileRows(rows)));
    const uint32_t maxTeams = kAicCount / teamWidth;
    return (groups < maxTeams ? groups : maxTeams) * teamWidth;
}

constexpr bool IsSupportedGeometry(uint32_t hidden, uint32_t memoryWidth)
{
    return (hidden == kPanelHidden && memoryWidth == kPanelMemoryWidth) ||
           (hidden == kWaveHidden && memoryWidth == kWaveMemoryWidth);
}

constexpr bool IsSupportedRows(uint32_t rows)
{
    return rows >= kMinRows && rows <= kMaxRows && (rows % kRowsAlignment) == 0U;
}

constexpr Route SelectRoute(uint32_t rows, uint32_t hidden, uint32_t memoryWidth, bool fp8)
{
    if (!IsSupportedRows(rows) || !IsSupportedGeometry(hidden, memoryWidth)) {
        return Route::kInvalid;
    }
    const bool panelGeometry = memoryWidth == kPanelMemoryWidth;
    if (fp8) {
        if (!panelGeometry && (rows % kWaveRowAlignment) != 0U) {
            return Route::kInvalid;
        }
        return panelGeometry ? Route::kFp8Panels : Route::kFp8Waves;
    }
    if (!panelGeometry) {
        return Route::kDynamicWave;
    }

    const uint32_t groups = rows / 256U;
    const uint32_t tile = groups < 8U ? 128U : 256U;
    const uint32_t owners = groups <= 12U ? 4U : 2U;
    const uint32_t waves = static_cast<uint32_t>(CeilDiv((rows / tile) * owners, 32U));
    const double flat = 60.168 + 83.646 * static_cast<double>(groups);
    const double grouped =
        52.448 + static_cast<double>(waves) * (tile == 128U ? 353.175 : (owners == 4U ? 544.288 : 928.741));
    return flat < grouped ? Route::kBf16Panels : Route::kDynamicPanel;
}

constexpr uint64_t PanelsWorkspaceBytes(uint64_t rows, uint32_t hidden)
{
    const uint64_t keyCache = rows * hidden * sizeof(uint16_t);
    const uint64_t control = keyCache * (1U + kHeadCount);
    return control + static_cast<uint64_t>(kMaxCores) * kControlWords * sizeof(uint32_t);
}

constexpr uint64_t TeamsWorkspaceBytes(uint64_t rows, uint32_t hidden, uint32_t slots)
{
    const uint64_t sharedValue = rows * kHeadCount * hidden * sizeof(uint16_t);
    const uint64_t stats = sharedValue + rows * hidden * sizeof(uint16_t);
    const uint64_t epochAck = stats + rows * 4U * 24U * sizeof(float);
    return epochAck + static_cast<uint64_t>(slots) * kFlagStride * sizeof(uint32_t);
}

constexpr uint64_t DynamicWorkspaceBytes(uint64_t rows, uint32_t hidden, uint32_t memoryWidth)
{
    const uint64_t quantMemory = TeamsWorkspaceBytes(rows, hidden, 1U);
    const uint64_t quantWeights = quantMemory + rows * memoryWidth;
    const uint64_t control = quantWeights + static_cast<uint64_t>(kHeadCount) * memoryWidth * hidden;
    return control + static_cast<uint64_t>(kMaxLanes) * kControlWords * sizeof(uint32_t);
}

constexpr uint64_t WorkspaceBytesFor(uint64_t rows, uint32_t hidden, uint32_t memoryWidth, Route route)
{
    if (route == Route::kBf16Panels || route == Route::kFp8Panels) {
        return PanelsWorkspaceBytes(rows, hidden);
    }
    if (route == Route::kFp8Waves) {
        return TeamsWorkspaceBytes(rows, hidden, kWaveSlots);
    }
    return DynamicWorkspaceBytes(rows, hidden, memoryWidth);
}

const char* RouteTag(Route route)
{
    switch (route) {
    case Route::kDynamicPanel:
        return "dynamic_panel";
    case Route::kBf16Panels:
        return "bf16_panels";
    case Route::kDynamicWave:
        return "dynamic_wave";
    case Route::kFp8Panels:
        return "fp8_panels";
    case Route::kFp8Waves:
        return "fp8_waves";
    default:
        return "invalid";
    }
}

} // namespace

std::vector<torch::Tensor> engram_mhc(
    std::vector<torch::Tensor> inputs, std::vector<torch::Tensor> outputs)
{
    TORCH_CHECK(inputs.size() == 10 || inputs.size() == 11,
                "engram_mhc expects 10 required inputs plus optional block_post_gamma");
    TORCH_CHECK(outputs.size() == 1, "engram_mhc expects 1 preallocated output tensor");

    const auto& residual_in = inputs[0];
    const auto& h_out = inputs[1];
    const auto& h_post = inputs[2];
    const auto& h_res = inputs[3];
    const auto& memory = inputs[4];
    const auto& key_weights = inputs[5];
    const auto& value_weights = inputs[6];
    const auto& key_gamma = inputs[7];
    const auto& query_gamma = inputs[8];
    const auto& post_gamma = inputs[9];
    const bool has_block_norm = inputs.size() == 11 && inputs[10].defined();
    const auto& residual_out = outputs[0];

    TORCH_CHECK(residual_in.device().type() == c10::DeviceType::PrivateUse1,
                "engram_mhc requires NPU tensors");
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (i == 10 && !inputs[i].defined()) {
            continue;
        }
        TORCH_CHECK(inputs[i].device() == residual_in.device() && inputs[i].is_contiguous(),
                    "engram_mhc inputs must be contiguous on the same NPU");
    }
    TORCH_CHECK(residual_out.device() == residual_in.device() && residual_out.is_contiguous(),
                "engram_mhc output must be contiguous on the same NPU");

    TORCH_CHECK(residual_in.dim() == 3 || residual_in.dim() == 4,
                "residual_in must be [T,4,H] or [B,S,4,H]");
    const int64_t hidden_i64 = residual_in.size(-1);
    const int64_t streams_i64 = residual_in.size(-2);
    const int64_t memory_width_i64 = memory.size(-1);
    TORCH_CHECK(streams_i64 == static_cast<int64_t>(kHeadCount) && hidden_i64 > 0 && memory_width_i64 > 0,
                "invalid residual_in or memory geometry");
    const int64_t rows_i64 = residual_in.numel() / (static_cast<int64_t>(kHeadCount) * hidden_i64);
    TORCH_CHECK(rows_i64 > 0 && rows_i64 <= std::numeric_limits<uint32_t>::max() &&
                    hidden_i64 <= std::numeric_limits<uint32_t>::max() &&
                    memory_width_i64 <= std::numeric_limits<uint32_t>::max(),
                "engram_mhc dimensions exceed uint32_t range");

    const uint32_t rows = static_cast<uint32_t>(rows_i64);
    const uint32_t hidden = static_cast<uint32_t>(hidden_i64);
    const uint32_t memory_width = static_cast<uint32_t>(memory_width_i64);
    const bool fp8_input = memory.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK(fp8_input || memory.scalar_type() == at::kBFloat16,
                "memory must be BF16 or FP8 E4M3FN");

    const Route route = SelectRoute(rows, hidden, memory_width, fp8_input);
    TORCH_CHECK(route != Route::kInvalid, "engram_mhc unsupported rows/geometry/route");

    uint32_t active_aic = kAicCount;
    if (route == Route::kDynamicPanel || route == Route::kDynamicWave) {
        active_aic = ActiveAicCount(rows, DynamicTeamWidth(rows));
    }
    const uint64_t workspace_bytes = WorkspaceBytesFor(rows, hidden, memory_width, route);
    TORCH_CHECK(workspace_bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "engram_mhc workspace size overflow");

    c10::DeviceGuard guard(residual_in.device());
    auto& runtime = engram_mhc_runtime();
    TORCH_CHECK(runtime.device.get_prop().soc_name.find("Ascend950") == 0,
                "engram_mhc requires Ascend 950");
    TORCH_CHECK(runtime.device.get_num_cube_cores() >= static_cast<int>(kAicCount),
                "engram_mhc requires at least 32 AIC cores");

    auto workspace = torch::empty(
        {static_cast<int64_t>(workspace_bytes)},
        torch::TensorOptions().dtype(torch::kUInt8).device(residual_in.device()));

    const std::string name = std::string("xpu_engram_mhc_") + RouteTag(route)
        + (has_block_norm ? "_bn" : "_nobn");
    const std::string source = "#define XPU_ENGRAM_MHC_KERNEL " + name
        + "\n#define XPU_ENGRAM_MHC_MODE " + std::to_string(static_cast<uint32_t>(route))
        + "\n#define XPU_ENGRAM_MHC_FP8_INPUT " + (fp8_input ? "1" : "0")
        + "\n#define XPU_ENGRAM_MHC_HAS_BLOCK_NORM " + (has_block_norm ? "1" : "0")
        + "\n#include <xpu_kernels/engram_mhc/kernel.hpp>\n";

    // Keep the compiler's end-of-kernel cache maintenance. Consecutive eager
    // launches may reuse the argument area with different GM addresses.
    const auto kernel = runtime.compile(name, source);
    void* block_post_gamma_ptr = has_block_norm ? inputs[10].data_ptr() : nullptr;
    launch_resident(kernel, active_aic,
        residual_in.data_ptr(),
        h_out.data_ptr(),
        h_post.data_ptr(),
        h_res.data_ptr(),
        memory.data_ptr(),
        key_weights.data_ptr(),
        value_weights.data_ptr(),
        key_gamma.data_ptr(),
        query_gamma.data_ptr(),
        post_gamma.data_ptr(),
        block_post_gamma_ptr,
        residual_out.data_ptr(),
        workspace.data_ptr(),
        rows,
        hidden,
        active_aic);

    return outputs;
}
