/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// NPU-only DeepJIT host adapter for the CANN-licensed engram_mhc_backward kernel.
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

constexpr uint32_t kStreams = 4U;
constexpr uint32_t kTile = 256U;
constexpr uint32_t kMaxHidden = 7168U;
constexpr uint32_t kBlockDim = 32U;
constexpr uint32_t kBlockNormFlag = 1U;
constexpr uint32_t kFloatPostFlag = 2U;
constexpr uint32_t kModeBf16 = 0U;
constexpr uint32_t kModeFp8TwoSegment = 1U;

constexpr size_t kRequiredInputs = 18;
constexpr size_t kTotalOutputs = 11;

enum InputIdx : size_t {
    kX = 0,
    kHOut = 1,
    kHPost = 2,
    kHRes = 3,
    kMemory = 4,
    kKeyWeights = 5,
    kValueWeights = 6,
    kKeyGamma = 7,
    kQueryGamma = 8,
    kPostGamma = 9,
    kDy = 10,
    kHidden = 11,
    kScore = 12,
    kGate = 13,
    kKey = 14,
    kValue = 15,
    kMixed = 16,
    kDelta = 17,
    kBlockGamma = 18,
};

Runtime& engram_mhc_backward_runtime()
{
    static auto runtime = [] {
        const char* value = std::getenv("XPU_KERNELS_ROOT");
        TORCH_CHECK(value, "XPU_KERNELS_ROOT must identify native resources");
        const auto root = std::filesystem::absolute(value).lexically_normal();
        return deep_jit::create_lazy_jit<deep_jit::Ascend>(deep_jit::Config(
            root, "XPU_KERNELS", "engram-mhc-backward", {root / "kernels" / "include"}, {"xpu_kernels/"}));
    }();
    return *runtime.get();
}

// Workspace layout used by the device contract.  proj is only the BF16 value
// projection (2*T*H); key projection scratch lives in acc.
constexpr uint64_t WorkspaceBytes(uint32_t t, uint32_t h, uint32_t k, uint32_t mode)
{
    // Per worker: 4 key, 4 query, 1 post, 4 block gamma rows and the post-gamma carry.
    const uint64_t common = 2ULL * t * h + 4ULL * t * h * sizeof(uint16_t) + 64ULL * 14ULL * h * sizeof(float);
    switch (mode) {
    case kModeBf16:
        return common + 4ULL * t * h + static_cast<uint64_t>(t) * k + 4ULL * k * h;
    case kModeFp8TwoSegment:
        return common + 4ULL * t * h;
    default:
        return 0;
    }
}

} // namespace

std::vector<torch::Tensor> engram_mhc_backward(std::vector<torch::Tensor> inputs, std::vector<torch::Tensor> outputs)
{
    TORCH_CHECK(
        inputs.size() == kRequiredInputs || inputs.size() == kRequiredInputs + 1,
        "engram_mhc_backward expects 18 required inputs and 1 optional block_post_gamma input");
    TORCH_CHECK(outputs.size() == kTotalOutputs, "engram_mhc_backward expects 11 preallocated outputs");

    const auto& x = inputs[kX];
    const auto& memory = inputs[kMemory];
    const auto& post_gamma = inputs[kPostGamma];
    const bool has_block_gamma = inputs.size() == kRequiredInputs + 1 && inputs[kBlockGamma].defined();

    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "engram_mhc_backward requires NPU tensors");
    for (size_t i = 0; i < kRequiredInputs; ++i) {
        TORCH_CHECK(
            inputs[i].defined() && inputs[i].device() == x.device() && inputs[i].is_contiguous(),
            "engram_mhc_backward inputs must be defined and contiguous on the same NPU");
    }
    if (has_block_gamma) {
        TORCH_CHECK(
            inputs[kBlockGamma].device() == x.device() && inputs[kBlockGamma].is_contiguous(),
            "engram_mhc_backward block_post_gamma must be contiguous on the same NPU");
    }
    for (size_t i = 0; i < kTotalOutputs; ++i) {
        TORCH_CHECK(
            outputs[i].defined() && outputs[i].device() == x.device() && outputs[i].is_contiguous(),
            "engram_mhc_backward outputs must be defined and contiguous on the same NPU");
    }

    const int64_t rank = x.dim();
    TORCH_CHECK((rank == 3 || rank == 4) && memory.dim() == rank - 1, "engram_mhc_backward expects 3D or 4D x");
    TORCH_CHECK(x.size(rank - 2) == static_cast<int64_t>(kStreams), "engram_mhc_backward requires 4 residual streams");

    const int64_t h_i64 = x.size(rank - 1);
    const int64_t k_i64 = memory.size(rank - 2);
    constexpr uint64_t kU32Max = std::numeric_limits<uint32_t>::max();
    TORCH_CHECK(
        h_i64 > 0 && h_i64 <= static_cast<int64_t>(kMaxHidden) && k_i64 > 0 &&
            (h_i64 % kTile == 0) && (k_i64 % kTile == 0) &&
            static_cast<uint64_t>(k_i64) <= kU32Max / kStreams / static_cast<uint64_t>(h_i64),
        "engram_mhc_backward requires 0 < H <= 7168, K > 0, and H, K multiples of 256");

    uint64_t t_u64 = 1;
    for (int64_t i = 0; i < rank - 2; ++i) {
        const int64_t dim = x.size(i);
        TORCH_CHECK(dim > 0 && static_cast<uint64_t>(dim) <= kU32Max / t_u64, "invalid engram_mhc_backward batch shape");
        t_u64 *= static_cast<uint64_t>(dim);
    }
    const uint64_t h_u64 = static_cast<uint64_t>(h_i64);
    const uint64_t k_u64 = static_cast<uint64_t>(k_i64);
    // Offsets within acc include both gradient planes and the converted operands.
    TORCH_CHECK(
        (t_u64 % kTile == 0) && t_u64 <= kU32Max / kStreams / h_u64 && t_u64 <= kU32Max / k_u64 &&
            kStreams * t_u64 * h_u64 + 2ULL * t_u64 * k_u64 + 4ULL * k_u64 * h_u64 <= kU32Max,
        "engram_mhc_backward requires T to be a multiple of 256 and within uint32 offset limits");

    const auto projection_dtype = memory.scalar_type();
    const auto post_dtype = post_gamma.scalar_type();
    TORCH_CHECK(
        projection_dtype == at::kBFloat16 || projection_dtype == at::kFloat8_e4m3fn,
        "engram_mhc_backward projection dtype must be BF16 or FP8 E4M3FN");
    TORCH_CHECK(
        post_dtype == at::kBFloat16 || post_dtype == at::kFloat,
        "engram_mhc_backward post_gamma dtype must be BF16 or FP32");
    if (has_block_gamma) {
        const auto& bg = inputs[kBlockGamma];
        TORCH_CHECK(
            bg.scalar_type() == at::kFloat && bg.dim() == 1 && bg.size(0) == static_cast<int64_t>(kStreams * h_u64),
            "engram_mhc_backward block_post_gamma must be 1D FP32 of length 4*H");
        TORCH_CHECK(
            outputs[10].scalar_type() == at::kFloat && outputs[10].numel() == static_cast<int64_t>(kStreams * h_u64),
            "engram_mhc_backward d_block_post_gamma must be FP32 of length 4*H");
    }

    const uint32_t t = static_cast<uint32_t>(t_u64);
    const uint32_t h = static_cast<uint32_t>(h_u64);
    const uint32_t k = static_cast<uint32_t>(k_u64);
    const uint32_t flags = (has_block_gamma ? kBlockNormFlag : 0U) | (post_dtype == at::kFloat ? kFloatPostFlag : 0U);
    const uint32_t mode = (projection_dtype == at::kFloat8_e4m3fn) ? kModeFp8TwoSegment : kModeBf16;

    const uint64_t workspace_bytes = WorkspaceBytes(t, h, k, mode);
    TORCH_CHECK(
        workspace_bytes > 0 && workspace_bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
        "invalid engram_mhc_backward workspace size");

    c10::DeviceGuard guard(x.device());
    auto& runtime = engram_mhc_backward_runtime();
    TORCH_CHECK(runtime.device.get_prop().soc_name.find("Ascend950") == 0, "engram_mhc_backward requires Ascend 950");
    TORCH_CHECK(
        runtime.device.get_num_cube_cores() >= static_cast<int64_t>(kBlockDim),
        "engram_mhc_backward requires at least 32 AIC cores");

    auto workspace = torch::empty(
        {static_cast<int64_t>(workspace_bytes)},
        torch::TensorOptions().dtype(at::kByte).device(x.device()));

    const std::string name = (mode == kModeFp8TwoSegment)
        ? "xpu_engram_mhc_backward_fp8"
        : "xpu_engram_mhc_backward_bf16";
    const std::string source =
        "#define XPU_ENGRAM_MHC_BACKWARD_KERNEL " + name +
        "\n#define XPU_ENGRAM_MHC_BACKWARD_MODE " + std::to_string(mode) + "U" +
        "\n#include <xpu_kernels/engram_mhc_backward/kernel.hpp>\n";
    // Keep the compiler's end-of-kernel cache maintenance. Consecutive eager
    // launches may reuse the argument area with different GM addresses.
    const auto kernel = runtime.compile(name, source);

    void* bg_ptr = has_block_gamma ? inputs[kBlockGamma].data_ptr() : nullptr;
    void* dbg_ptr = (has_block_gamma && outputs[10].numel() > 0) ? outputs[10].data_ptr() : nullptr;

    launch_resident(kernel, kBlockDim,
        inputs[kX].data_ptr(), inputs[kHOut].data_ptr(), inputs[kHPost].data_ptr(), inputs[kHRes].data_ptr(),
        inputs[kMemory].data_ptr(), inputs[kKeyWeights].data_ptr(), inputs[kValueWeights].data_ptr(),
        inputs[kKeyGamma].data_ptr(), inputs[kQueryGamma].data_ptr(), inputs[kPostGamma].data_ptr(),
        inputs[kDy].data_ptr(), inputs[kHidden].data_ptr(), inputs[kScore].data_ptr(), inputs[kGate].data_ptr(),
        inputs[kKey].data_ptr(), inputs[kValue].data_ptr(), inputs[kMixed].data_ptr(), inputs[kDelta].data_ptr(),
        bg_ptr,
        outputs[0].data_ptr(), outputs[1].data_ptr(), outputs[2].data_ptr(), outputs[3].data_ptr(),
        outputs[4].data_ptr(), outputs[5].data_ptr(), outputs[6].data_ptr(), outputs[7].data_ptr(),
        outputs[8].data_ptr(), outputs[9].data_ptr(), dbg_ptr,
        workspace.data_ptr(),
        t, h, k, flags);

    return outputs;
}
