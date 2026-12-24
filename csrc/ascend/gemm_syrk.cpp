/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// NPU-only DeepJIT host adapter for the CANN-licensed Ascend950 GEMM SYRK kernel.
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <xpu_kernels/gemm_syrk/cost_model.hpp>

namespace {

using Runtime = deep_jit::Runtime<deep_jit::Ascend>;
using xpu_kernels::gemm_syrk::CoreMemory;
using xpu_kernels::gemm_syrk::DataType;
using xpu_kernels::gemm_syrk::LaunchMode;
using xpu_kernels::gemm_syrk::TilingParams;

Runtime& syrk_runtime()
{
    static auto runtime = [] {
        const char* value = std::getenv("XPU_KERNELS_ROOT");
        TORCH_CHECK(value, "XPU_KERNELS_ROOT must identify native resources");
        const auto root = std::filesystem::absolute(value).lexically_normal();
        return deep_jit::create_lazy_jit<deep_jit::Ascend>(deep_jit::Config(
            root, "XPU_KERNELS", "gemm-syrk", {root / "kernels" / "include"}, {"xpu_kernels/"}));
    }();
    return *runtime.get();
}

DataType to_syrk_dtype(const at::ScalarType dtype)
{
    switch (dtype) {
        case at::kBFloat16:
            return DataType::BF16;
        case at::kHalf:
            return DataType::FP16;
        case at::kFloat:
            return DataType::FP32;
        default:
            TORCH_CHECK(false, "gemm_syrk supports only BF16, FP16, and FP32 tensors");
    }
}

const char* dtype_tag(const DataType dtype)
{
    switch (dtype) {
        case DataType::BF16:
            return "bf16";
        case DataType::FP16:
            return "fp16";
        case DataType::FP32:
            return "fp32";
    }
    return "unknown";
}

const char* device_type_name(const DataType dtype)
{
    switch (dtype) {
        case DataType::BF16:
            return "bfloat16_t";
        case DataType::FP16:
            return "half";
        case DataType::FP32:
            return "float";
    }
    return "bfloat16_t";
}

} // namespace

std::vector<torch::Tensor> gemm_syrk(
    std::vector<torch::Tensor> inputs, std::vector<torch::Tensor> outputs,
    double alpha, double beta, bool transpose_a)
{
    TORCH_CHECK(inputs.size() == 1 || inputs.size() == 2,
                "gemm_syrk expects 1 or 2 input tensors (a, optional c)");
    TORCH_CHECK(outputs.size() == 1, "gemm_syrk expects 1 preallocated output tensor");

    const auto& a = inputs[0];
    const bool has_c = inputs.size() == 2;
    const auto& out = outputs[0];

    TORCH_CHECK(a.device().type() == c10::DeviceType::PrivateUse1, "gemm_syrk requires NPU tensors");
    TORCH_CHECK(a.is_contiguous() && out.is_contiguous(), "gemm_syrk requires contiguous tensors");
    TORCH_CHECK(out.device() == a.device(), "output must be on the same NPU as input a");
    TORCH_CHECK(a.dim() == 2 || a.dim() == 3, "input a must be rank 2 or 3");

    const DataType dtype = to_syrk_dtype(a.scalar_type());
    TORCH_CHECK(out.scalar_type() == a.scalar_type(), "output dtype must match input a");

    const uint32_t rank = static_cast<uint32_t>(a.dim());
    const int64_t batch_value = rank == 3 ? a.size(0) : 1;
    const int64_t physical_rows = a.size(rank - 2);
    const int64_t physical_cols = a.size(rank - 1);
    const int64_t logical_rows = transpose_a ? physical_cols : physical_rows;
    const int64_t logical_reduce = transpose_a ? physical_rows : physical_cols;
    constexpr int64_t max_dim = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(batch_value >= 0 && logical_rows >= 0 && logical_reduce >= 0 &&
                    batch_value <= max_dim && logical_rows <= max_dim && logical_reduce <= max_dim,
                "gemm_syrk dimensions must fit in int32");

    TORCH_CHECK(out.dim() == a.dim(), "output rank must match input a");
    if (rank == 3) {
        TORCH_CHECK(out.size(0) == batch_value, "output batch size must match input a");
    }
    TORCH_CHECK(out.size(rank - 2) == logical_rows && out.size(rank - 1) == logical_rows,
                "output must have square shape matching logical rows of a");
    at::assert_no_overlap(out, a);

    bool same_view = false;
    if (has_c) {
        const auto& c = inputs[1];
        TORCH_CHECK(c.device() == a.device() && c.is_contiguous(),
                    "input c must be contiguous on the same NPU as input a");
        TORCH_CHECK(c.scalar_type() == a.scalar_type() && c.sizes() == out.sizes(),
                    "input c must match output shape and dtype");
        at::assert_no_overlap(out, c);
        same_view = a.numel() > 0 && a.data_ptr() == c.data_ptr() && a.sizes() == c.sizes();
    }

    const float alpha_f = static_cast<float>(alpha);
    const float beta_f = static_cast<float>(beta);
    TORCH_CHECK((beta == 0.0 && beta_f == 0.0f) || has_c, "nonzero beta requires residual tensor c");

    TilingParams params{};
    params.transposeA = transpose_a;
    params.assumeSymmetricA = false;
    params.sameView = same_view;
    params.inplace = false;
    params.mirror = false;
    params.dtype = dtype;
    params.batches = static_cast<int32_t>(batch_value);
    params.rows = static_cast<int32_t>(logical_rows);
    params.reductionSize = static_cast<int32_t>(logical_reduce);
    params.stride = static_cast<int32_t>(physical_cols);
    params.alpha = alpha_f;
    params.beta = beta_f;
    params.rank = rank;
    params.physicalRows = physical_rows;
    params.physicalColumns = physical_cols;
    params.degenerate = params.batches == 0 || params.rows == 0 || params.reductionSize == 0 || params.alpha == 0.0f;

    TORCH_CHECK(xpu_kernels::gemm_syrk::CheckTensorSizes(params), "gemm_syrk tensor size overflow");

    if (params.batches == 0 || params.rows == 0) {
        return outputs;
    }

    c10::DeviceGuard guard(a.device());
    auto& runtime = syrk_runtime();
    TORCH_CHECK(runtime.device.get_prop().soc_name.find("Ascend950") == 0,
                "gemm_syrk requires Ascend 950");

    const uint32_t available_cores = static_cast<uint32_t>(runtime.device.get_num_cube_cores());
    TORCH_CHECK(available_cores > 0, "gemm_syrk requires at least one Ascend 950 cube core");

    // Ascend950 (dav-3510) per-core buffer capacities matching CANN platform definitions.
    constexpr uint64_t ASCEND950_L1_BYTES = 512ULL * 1024;
    constexpr uint64_t ASCEND950_L0A_BYTES = 64ULL * 1024;
    constexpr uint64_t ASCEND950_L0B_BYTES = 64ULL * 1024;
    constexpr uint64_t ASCEND950_L0C_BYTES = 256ULL * 1024;
    const uint64_t ASCEND950_L2_BYTES = runtime.device.get_num_l2_cache_bytes();

    params.memory = CoreMemory{
        static_cast<uint64_t>(runtime.device.get_num_ubuf_bytes_per_vec_core()),
        ASCEND950_L1_BYTES,
        ASCEND950_L0A_BYTES,
        ASCEND950_L0B_BYTES,
        ASCEND950_L0C_BYTES,
        ASCEND950_L2_BYTES,
    };

    TORCH_CHECK(xpu_kernels::gemm_syrk::SelectSchedule(params, available_cores),
                "gemm_syrk could not find a feasible tile schedule within Ascend 950 device limits");

    const LaunchMode mode = xpu_kernels::gemm_syrk::SelectLaunchMode(params);
    const uint64_t mode_value = static_cast<uint64_t>(mode);
    const std::string name = std::string("xpu_gemm_syrk_") + dtype_tag(dtype) + "_m" + std::to_string(mode_value);
    const std::string source = "#define XPU_GEMM_SYRK_KERNEL " + name
        + "\n#define XPU_GEMM_SYRK_TYPE " + device_type_name(dtype)
        + "\n#define XPU_GEMM_SYRK_MODE " + std::to_string(mode_value)
        + "\n#include <xpu_kernels/gemm_syrk/kernel.hpp>\n";

    const auto kernel = runtime.compile(name, source, {.extra_bisheng_flags = {"--cce-auto-sync=off"}});
    void* input_ptr = a.numel() > 0 ? a.data_ptr() : out.data_ptr();
    void* residual_ptr = (has_c && inputs[1].numel() > 0) ? inputs[1].data_ptr() : out.data_ptr();

    runtime.launch(
        kernel,
        {.num_blocks = params.cores, .num_launch_timeout_secs = 30},
        input_ptr,
        residual_ptr,
        out.data_ptr(),
        params.batches,
        params.rows,
        params.reductionSize,
        params.cores,
        static_cast<int32_t>(params.transposeA),
        static_cast<int32_t>(params.mirror),
        params.tileSize,
        params.stride,
        params.baseK,
        params.panelK,
        static_cast<int32_t>(params.dtype == DataType::FP32),
        static_cast<uint32_t>(params.assumeSymmetricA),
        static_cast<uint32_t>(params.roundRobin),
        static_cast<int32_t>(params.sameView),
        static_cast<int32_t>(params.inplace),
        params.alpha,
        params.beta);

    return outputs;
}
