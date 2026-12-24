/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/runtime/runtime.hpp>

namespace {

using Runtime = deep_jit::Runtime<deep_jit::Ascend>;

constexpr uint64_t CUBE_BLOCK = 16UL;
constexpr uint64_t ONE_BLK_SIZE = 32UL;
constexpr uint64_t MX_SCALE_GROUP_SIZE = 64UL;
constexpr uint64_t KN_ALIGN = 256UL;
constexpr int64_t MAX_GROUP_NUM = 1024;

// Ascend 950 (dav-3510) on-chip buffer capacities per AIC core.
constexpr uint64_t ASCEND950_L1_SIZE = 512UL * 1024UL;
constexpr uint64_t ASCEND950_L0A_SIZE = 64UL * 1024UL;
constexpr uint64_t ASCEND950_L0B_SIZE = 64UL * 1024UL;
constexpr uint64_t ASCEND950_L0C_SIZE = 256UL * 1024UL;
constexpr uint64_t L1_DOUBLE_BUFFER = 2UL;

// Epilogue UB accounting constants from GroupedMatmulActivationQuantTiling950.
constexpr uint64_t MX_EPILOGUE_MAX_ELEMENTS_PER_AIV = 128UL * 256UL;
constexpr uint32_t EPILOGUE_UB_SINGLE_BUFFER_COUNT = 1U;
constexpr uint32_t EPILOGUE_UB_DOUBLE_BUFFER_COUNT = 2U;
constexpr uint32_t EPILOGUE_SCALE_INTERMEDIATE_COUNT = 2U;
constexpr uint64_t EPILOGUE_BASE_M_SEARCH_STEP = CUBE_BLOCK;

inline uint64_t CeilDiv(uint64_t a, uint64_t b)
{
    return (a + b - 1UL) / b;
}

inline uint64_t CeilAlign(uint64_t a, uint64_t b)
{
    return CeilDiv(a, b) * b;
}

Runtime& gmm_activation_quant_runtime()
{
    static auto runtime = [] {
        const char* value = std::getenv("XPU_KERNELS_ROOT");
        TORCH_CHECK(value, "XPU_KERNELS_ROOT must identify native resources");
        const auto root = std::filesystem::absolute(value).lexically_normal();
        return deep_jit::create_lazy_jit<deep_jit::Ascend>(deep_jit::Config(
            root, "XPU_KERNELS", "grouped-matmul-activation-quant",
            {root / "kernels" / "include"}, {"xpu_kernels/"}));
    }();
    return *runtime.get();
}

struct Mxfp8Tiling {
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t kAL1 = 0;
    uint32_t kBL1 = 0;
    uint32_t scaleKAL1 = 0;
    uint32_t scaleKBL1 = 0;
    uint8_t dbL0C = 2;
};

uint64_t CalcEpilogueUbBytes(uint64_t baseM, uint64_t baseN, uint32_t bufferCount, uint32_t kernelTaskRatio)
{
    const uint32_t effectiveBufferCount = std::max(bufferCount, EPILOGUE_UB_SINGLE_BUFFER_COUNT);
    const uint64_t mPerVector = CeilDiv(baseM, static_cast<uint64_t>(kernelTaskRatio));
    const uint64_t maxBlockCount = mPerVector * baseN;
    const uint64_t maxScaleCount = CeilDiv(maxBlockCount, ONE_BLK_SIZE);
    const uint64_t afterIn = maxBlockCount * sizeof(float);
    const uint64_t scaleBlockBytes = mPerVector * ONE_BLK_SIZE * sizeof(int8_t);
    const uint64_t singleBufferBytes =
        afterIn + maxBlockCount * sizeof(int8_t) + maxScaleCount * sizeof(int8_t) +
        maxBlockCount * sizeof(uint16_t) +
        maxScaleCount * sizeof(uint16_t) * EPILOGUE_SCALE_INTERMEDIATE_COUNT + scaleBlockBytes;
    const uint64_t extraBufferBytes = maxBlockCount * sizeof(int8_t) + scaleBlockBytes;
    return singleBufferBytes + (effectiveBufferCount - EPILOGUE_UB_SINGLE_BUFFER_COUNT) * extraBufferBytes;
}

uint64_t CalcL1Bytes(uint64_t baseM, uint64_t baseN, uint64_t kAL1, uint64_t kBL1, uint64_t scaleKL1)
{
    const uint64_t aBytes = baseM * kAL1;
    const uint64_t bBytes = baseN * kBL1;
    // MX scale has 2 bytes per 64 K elements (= scaleKL1 / 32 bytes per row/col); align each row to 32B.
    const uint64_t scaleRowBytes = CeilAlign(CeilDiv(scaleKL1, ONE_BLK_SIZE), ONE_BLK_SIZE);
    const uint64_t scaleABytes = CeilAlign(baseM, CUBE_BLOCK) * scaleRowBytes;
    const uint64_t scaleBBytes = CeilAlign(baseN, CUBE_BLOCK) * scaleRowBytes;
    return L1_DOUBLE_BUFFER * (aBytes + bBytes + scaleABytes + scaleBBytes);
}

Mxfp8Tiling ComputeMxfp8Tiling(
    uint64_t groupNum,
    uint64_t m,
    uint64_t n,
    uint64_t k,
    uint64_t aicCores,
    uint64_t ubSize,
    uint32_t kernelTaskRatio)
{
    Mxfp8Tiling tiling{};
    const uint64_t avgGroupM = std::max<uint64_t>(1UL, CeilDiv(m, groupNum));

    // Choose baseN in {256, 128, 64} to balance cube efficiency and multi-core saturation.
    // N is a multiple of 256, so all candidates divide N cleanly with no N-tail.
    uint64_t baseN = 256UL;
    uint64_t baseM = std::min<uint64_t>(128UL, CeilAlign(avgGroupM, CUBE_BLOCK));
    auto approxTiles = [&](uint64_t bm, uint64_t bn) -> uint64_t {
        return groupNum * CeilDiv(avgGroupM, bm) * CeilDiv(n, bn);
    };
    if (approxTiles(baseM, 256UL) < aicCores) {
        if (approxTiles(baseM, 128UL) >= aicCores) {
            baseN = 128UL;
        } else {
            baseN = 128UL;
            if (baseM > 64UL && approxTiles(64UL, baseN) > approxTiles(baseM, baseN)) {
                baseM = 64UL;
            }
            if (approxTiles(baseM, baseN) < aicCores) {
                baseN = 64UL;
            }
        }
    }

    // Clamp baseM by MX epilogue UB capacity (exact formula from GroupedMatmulActivationQuantTiling950).
    const uint64_t maxBaseMByUb = (static_cast<uint64_t>(kernelTaskRatio) * MX_EPILOGUE_MAX_ELEMENTS_PER_AIV /
                                   baseN / CUBE_BLOCK) * CUBE_BLOCK;
    TORCH_CHECK(maxBaseMByUb > 0, "baseN=", baseN, " exceeds MX epilogue UB capacity");
    baseM = std::min(CeilAlign(baseM, CUBE_BLOCK), maxBaseMByUb);

    // AdjustBasicBlockForEpilogueDoubleBuffer: shrink baseM if it unlocks epilogue double-buffering
    // without increasing per-group M tile count.
    if (CalcEpilogueUbBytes(baseM, baseN, EPILOGUE_UB_DOUBLE_BUFFER_COUNT, kernelTaskRatio) > ubSize) {
        const uint64_t originalBlockCount = CeilDiv(avgGroupM, baseM);
        for (uint64_t candidate = baseM; candidate >= EPILOGUE_BASE_M_SEARCH_STEP;
             candidate -= EPILOGUE_BASE_M_SEARCH_STEP) {
            if (CalcEpilogueUbBytes(candidate, baseN, EPILOGUE_UB_DOUBLE_BUFFER_COUNT, kernelTaskRatio) > ubSize) {
                continue;
            }
            if (CeilDiv(avgGroupM, candidate) <= originalBlockCount) {
                baseM = candidate;
            }
            break;
        }
    }

    // Ensure single-buffer UB always fits.
    while (baseM > CUBE_BLOCK &&
           CalcEpilogueUbBytes(baseM, baseN, EPILOGUE_UB_SINGLE_BUFFER_COUNT, kernelTaskRatio) > ubSize) {
        baseM -= CUBE_BLOCK;
    }
    TORCH_CHECK(CalcEpilogueUbBytes(baseM, baseN, EPILOGUE_UB_SINGLE_BUFFER_COUNT, kernelTaskRatio) <= ubSize,
                "epilogue single-buffer UB budget is insufficient");

    // Choose largest baseK in {256, 128, 64} that fits double-buffered L0A and L0B (64 KB each).
    uint64_t baseK = 64UL;
    for (uint64_t candidateK : {256UL, 128UL, 64UL}) {
        if (candidateK <= k &&
            baseM * candidateK * 2UL <= ASCEND950_L0A_SIZE &&
            baseN * candidateK * 2UL <= ASCEND950_L0B_SIZE) {
            baseK = candidateK;
            break;
        }
    }

    // L0C double buffering (FP32 accumulator).
    const uint8_t dbL0C = (baseM * baseN * sizeof(float) * 2UL <= ASCEND950_L0C_SIZE) ? 2U : 1U;

    // L1 K-window tiling: choose largest power-of-two stepK <= k / baseK fitting double-buffered L1.
    const uint64_t maxStepK = k / baseK;
    uint64_t stepK = 1UL;
    while (stepK * 2UL <= maxStepK) {
        const uint64_t nextK = stepK * 2UL * baseK;
        const uint64_t nextScaleK = std::min(CeilAlign(nextK, MX_SCALE_GROUP_SIZE), CeilAlign(k, MX_SCALE_GROUP_SIZE));
        if (CalcL1Bytes(baseM, baseN, nextK, nextK, nextScaleK) <= ASCEND950_L1_SIZE) {
            stepK *= 2UL;
        } else {
            break;
        }
    }
    const uint64_t kL1 = stepK * baseK;
    const uint64_t scaleKL1 = std::min(CeilAlign(kL1, MX_SCALE_GROUP_SIZE), CeilAlign(k, MX_SCALE_GROUP_SIZE));
    TORCH_CHECK(CalcL1Bytes(baseM, baseN, kL1, kL1, scaleKL1) <= ASCEND950_L1_SIZE,
                "L1 buffer capacity exceeded for MXFP8 grouped matmul tiling");

    tiling.baseM = static_cast<uint32_t>(baseM);
    tiling.baseN = static_cast<uint32_t>(baseN);
    tiling.baseK = static_cast<uint32_t>(baseK);
    tiling.kAL1 = static_cast<uint32_t>(kL1);
    tiling.kBL1 = static_cast<uint32_t>(kL1);
    tiling.scaleKAL1 = static_cast<uint32_t>(scaleKL1);
    tiling.scaleKBL1 = static_cast<uint32_t>(scaleKL1);
    tiling.dbL0C = dbL0C;
    return tiling;
}

} // namespace

std::vector<torch::Tensor> grouped_matmul_activation_quant(
    std::vector<torch::Tensor> inputs,
    std::vector<torch::Tensor> outputs)
{
    TORCH_CHECK(inputs.size() == 5,
                "grouped_matmul_activation_quant expects 5 inputs: [x, groupList, weight, weightScale, xScale]");
    TORCH_CHECK(outputs.size() == 2,
                "grouped_matmul_activation_quant expects 2 outputs: [y, yScale]");

    const auto& x = inputs[0];
    const auto& groupList = inputs[1];
    const auto& weight = inputs[2];
    const auto& weightScale = inputs[3];
    const auto& xScale = inputs[4];
    const auto& y = outputs[0];
    const auto& yScale = outputs[1];

    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1,
                "grouped_matmul_activation_quant requires NPU tensors");
    for (const auto& tensor : inputs) {
        TORCH_CHECK(tensor.device() == x.device() && tensor.is_contiguous(),
                    "all inputs must be contiguous on the same NPU");
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        TORCH_CHECK(outputs[i].device() == x.device() && outputs[i].is_contiguous(),
                    "all outputs must be contiguous on the same NPU");
        for (const auto& input : inputs) {
            at::assert_no_overlap(outputs[i], input);
        }
        for (size_t j = 0; j < i; ++j) {
            at::assert_no_overlap(outputs[i], outputs[j]);
        }
    }

    TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn &&
                    weight.scalar_type() == at::kFloat8_e4m3fn &&
                    y.scalar_type() == at::kFloat8_e4m3fn,
                "x, weight, and y must be FLOAT8_E4M3FN");
    TORCH_CHECK(groupList.scalar_type() == at::kLong, "groupList must be INT64");
    TORCH_CHECK(weightScale.scalar_type() == at::kByte &&
                    xScale.scalar_type() == at::kByte &&
                    yScale.scalar_type() == at::kByte,
                "weightScale, xScale, and yScale must be uint8 (FP8 E8M0)");

    TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
    TORCH_CHECK(groupList.dim() == 1, "groupList must be 1D [E]");
    TORCH_CHECK(weight.dim() == 5, "weight must be 5D NZ [E, N/32, K/16, 16, 32]");
    TORCH_CHECK(weightScale.dim() == 4, "weightScale must be 4D [E, K/64, N, 2]");
    TORCH_CHECK(xScale.dim() == 3, "xScale must be 3D [M, K/64, 2]");
    TORCH_CHECK(y.dim() == 2, "y must be 2D [M, N]");
    TORCH_CHECK(yScale.dim() == 3, "yScale must be 3D [M, N/64, 2]");

    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t e = groupList.size(0);
    const int64_t n = weightScale.size(2);

    TORCH_CHECK(m >= 0, "M must be non-negative");
    TORCH_CHECK(e >= 1 && e <= MAX_GROUP_NUM, "E must be in [1, 1024]");
    TORCH_CHECK(k > 0 && (k % static_cast<int64_t>(KN_ALIGN)) == 0, "K must be a positive multiple of 256");
    TORCH_CHECK(n > 0 && (n % static_cast<int64_t>(KN_ALIGN)) == 0, "N must be a positive multiple of 256");

    TORCH_CHECK(weight.size(0) == e && weight.size(1) == n / 32 && weight.size(2) == k / 16 &&
                    weight.size(3) == 16 && weight.size(4) == 32,
                "weight shape must be [E, N/32, K/16, 16, 32]");
    TORCH_CHECK(weightScale.size(0) == e && weightScale.size(1) == k / 64 &&
                    weightScale.size(2) == n && weightScale.size(3) == 2,
                "weightScale shape must be [E, K/64, N, 2]");
    TORCH_CHECK(xScale.size(0) == m && xScale.size(1) == k / 64 && xScale.size(2) == 2,
                "xScale shape must be [M, K/64, 2]");
    TORCH_CHECK(y.size(0) == m && y.size(1) == n, "y shape must be [M, N]");
    TORCH_CHECK(yScale.size(0) == m && yScale.size(1) == n / 64 && yScale.size(2) == 2,
                "yScale shape must be [M, N/64, 2]");

    if (m == 0) {
        return outputs;
    }

    c10::DeviceGuard guard(x.device());
    auto& runtime = gmm_activation_quant_runtime();
    TORCH_CHECK(runtime.device.get_prop().soc_name.find("Ascend950") == 0,
                "grouped_matmul_activation_quant requires Ascend 950");

    const int cores = static_cast<int>(runtime.device.get_num_cube_cores());
    TORCH_CHECK(cores > 0, "Ascend 950 cube core count must be positive");
    const uint64_t ubSize = static_cast<uint64_t>(runtime.device.get_num_ubuf_bytes_per_vec_core());

    constexpr uint32_t kernelTaskRatio = 2U;

    const Mxfp8Tiling tiling = ComputeMxfp8Tiling(
        static_cast<uint64_t>(e),
        static_cast<uint64_t>(m),
        static_cast<uint64_t>(n),
        static_cast<uint64_t>(k),
        static_cast<uint64_t>(cores),
        ubSize,
        kernelTaskRatio);

    const std::string name = "xpu_grouped_matmul_activation_quant_mxfp8";
    const std::string source = "#include <xpu_kernels/grouped_matmul_activation_quant/kernel.hpp>\n";

    const auto kernel = runtime.compile(name, source);
    runtime.launch(
        kernel,
        {.num_blocks = cores, .num_launch_timeout_secs = 30},
        x.data_ptr(),
        groupList.data_ptr(),
        weight.data_ptr(),
        weightScale.data_ptr(),
        xScale.data_ptr(),
        y.data_ptr(),
        yScale.data_ptr(),
        static_cast<uint32_t>(e),
        m,
        n,
        k,
        tiling.baseM,
        tiling.baseN,
        tiling.baseK,
        tiling.kAL1,
        tiling.kBL1,
        tiling.scaleKAL1,
        tiling.scaleKBL1,
        static_cast<uint32_t>(tiling.dbL0C));

    return outputs;
}
