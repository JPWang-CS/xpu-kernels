/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <torch/library.h>

#include "../../../../csrc_base/ops_common.h"

namespace custom::pangu_engram_mhc {
namespace {

constexpr int64_t kHeads = 4;
constexpr int64_t kPanelHidden = 3584;
constexpr int64_t kPanelMemoryWidth = 3840;
constexpr int64_t kWaveHidden = 7168;
constexpr int64_t kWaveMemoryWidth = 6144;

bool IsFixedEpsilon(double epsilon)
{
    return std::isfinite(epsilon) && static_cast<float>(epsilon) == 1e-6F;
}

void CheckPrefix(const at::Tensor& residual, const at::Tensor& value, int64_t tail, const char* name)
{
    TORCH_CHECK(value.dim() == residual.dim() - 2 + tail, name, " rank mismatch");
    for (int64_t i = 0; i < residual.dim() - 2; ++i) {
        TORCH_CHECK(value.sym_size(i) == residual.sym_size(i), name, " prefix mismatch");
    }
}

void Validate(
    const at::Tensor& residualIn, const at::Tensor& hOut, const at::Tensor& hPost, const at::Tensor& hRes,
    const at::Tensor& memory, const at::Tensor& keyWeights, const at::Tensor& valueWeights, const at::Tensor& keyGamma,
    const at::Tensor& queryGamma, const at::Tensor& postGamma, const c10::optional<at::Tensor>& blockPostGamma,
    double epsilon
)
{
    TORCH_CHECK(residualIn.dim() == 3 || residualIn.dim() == 4, "residual_in must be [T,4,H] or [B,S,4,H]");
    TORCH_CHECK(
        residualIn.scalar_type() == at::kBFloat16 && hOut.scalar_type() == at::kBFloat16,
        "residual_in and h_out must be BF16"
    );
    TORCH_CHECK(hPost.scalar_type() == at::kFloat && hRes.scalar_type() == at::kFloat, "h_post and h_res must be FP32");
    TORCH_CHECK(
        keyGamma.scalar_type() == at::kBFloat16 && queryGamma.scalar_type() == at::kBFloat16,
        "key_gamma and query_gamma must be BF16"
    );
    TORCH_CHECK(residualIn.sym_size(-2) == kHeads, "residual_in must have four streams");
    const auto rows = residualIn.dim() == 3 ? residualIn.sym_size(0) :
                                              residualIn.sym_size(0) * residualIn.sym_size(1);
    TORCH_CHECK(
        rows >= 1024 && rows <= 8192 && rows % 256 == 0, "flattened token count must be in [1024,8192] and 256-aligned"
    );
    const auto hidden = residualIn.sym_size(-1);
    const bool panelGeometry = hidden == kPanelHidden;
    const bool waveGeometry = hidden == kWaveHidden;
    TORCH_CHECK(panelGeometry || waveGeometry, "hidden size is unsupported");
    const auto memoryWidth = panelGeometry ? kPanelMemoryWidth : kWaveMemoryWidth;
    CheckPrefix(residualIn, hOut, 1, "h_out");
    CheckPrefix(residualIn, hPost, 1, "h_post");
    CheckPrefix(residualIn, hRes, 2, "h_res");
    TORCH_CHECK(
        hOut.sym_size(-1) == hidden && hPost.sym_size(-1) == kHeads && hRes.sym_size(-2) == kHeads &&
            hRes.sym_size(-1) == kHeads,
        "mHC shape mismatch"
    );
    CheckPrefix(residualIn, memory, 1, "memory");
    TORCH_CHECK(memory.sym_size(-1) == memoryWidth, "memory width mismatch");
    TORCH_CHECK(
        keyWeights.dim() == 3 && keyWeights.sym_size(0) == kHeads && keyWeights.sym_size(1) == memoryWidth &&
            keyWeights.sym_size(2) == hidden && valueWeights.dim() == 2 && valueWeights.sym_size(0) == memoryWidth &&
            valueWeights.sym_size(1) == hidden && keyGamma.dim() == 2 && keyGamma.sym_size(0) == kHeads &&
            keyGamma.sym_size(1) == hidden && queryGamma.dim() == 2 && queryGamma.sym_size(0) == kHeads &&
            queryGamma.sym_size(1) == hidden,
        "projection/gamma shapes mismatch"
    );
    const bool fp8 = memory.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK(!fp8 || !waveGeometry || rows % 1024 == 0, "FP8 wave scheduling requires groups of 1024 rows");
    TORCH_CHECK(fp8 || memory.scalar_type() == at::kBFloat16, "memory must be BF16 or FP8 E4M3FN");
    TORCH_CHECK(
        keyWeights.scalar_type() == memory.scalar_type() && valueWeights.scalar_type() == memory.scalar_type(),
        "memory/key/value dtypes must match"
    );
    TORCH_CHECK(postGamma.scalar_type() == (panelGeometry ? at::kFloat : at::kBFloat16), "post_gamma dtype mismatch");
    TORCH_CHECK(postGamma.dim() == 1 && postGamma.sym_size(0) == hidden, "post_gamma shape mismatch");
    if (blockPostGamma.has_value()) {
        const auto& blockGamma = *blockPostGamma;
        TORCH_CHECK(blockGamma.scalar_type() == at::kFloat, "block_post_gamma must be FP32");
        TORCH_CHECK(blockGamma.dim() == 1 && blockGamma.sym_size(0) == 4 * hidden,
                    "block_post_gamma shape mismatch");
    }
    for (const auto* input : {&hOut, &hPost, &hRes, &memory, &keyWeights, &valueWeights, &keyGamma, &queryGamma,
                              &postGamma}) {
        TORCH_CHECK(input->device() == residualIn.device(), "all inputs must be on the same device");
    }
    if (blockPostGamma.has_value()) {
        TORCH_CHECK(blockPostGamma->device() == residualIn.device(), "block_post_gamma must be on the same device");
    }
    TORCH_CHECK(IsFixedEpsilon(epsilon), "epsilon is fixed at 1e-6");
}

} // namespace

at::Tensor Meta(
    const at::Tensor& residualIn, const at::Tensor& hOut, const at::Tensor& hPost, const at::Tensor& hRes,
    const at::Tensor& memory, const at::Tensor& keyWeights, const at::Tensor& valueWeights, const at::Tensor& keyGamma,
    const at::Tensor& queryGamma, const at::Tensor& postGamma, const c10::optional<at::Tensor>& blockPostGamma,
    double epsilon
)
{
    Validate(
        residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma,
        blockPostGamma, epsilon
    );
    return at::empty_symint(residualIn.sym_sizes(), residualIn.options());
}

at::Tensor
Run(const at::Tensor& residualIn, const at::Tensor& hOut, const at::Tensor& hPost, const at::Tensor& hRes,
    const at::Tensor& memory, const at::Tensor& keyWeights, const at::Tensor& valueWeights, const at::Tensor& keyGamma,
    const at::Tensor& queryGamma, const at::Tensor& postGamma, const c10::optional<at::Tensor>& blockPostGamma,
    double epsilon)
{
    auto output = Meta(
        residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma,
        blockPostGamma, epsilon
    );
    EXEC_NPU_CMD(
        aclnnPanguEngramMhc, residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma,
        postGamma, blockPostGamma, epsilon, output
    );
    return output;
}

at::Tensor Autograd(
    const at::Tensor& residualIn, const at::Tensor& hOut, const at::Tensor& hPost, const at::Tensor& hRes,
    const at::Tensor& memory, const at::Tensor& keyWeights, const at::Tensor& valueWeights, const at::Tensor& keyGamma,
    const at::Tensor& queryGamma, const at::Tensor& postGamma, const c10::optional<at::Tensor>& blockPostGamma,
    double epsilon
)
{
    if (at::GradMode::is_enabled()) {
        TORCH_CHECK(
            !residualIn.requires_grad() && !hOut.requires_grad() && !hPost.requires_grad() && !hRes.requires_grad() &&
                !memory.requires_grad() && !keyWeights.requires_grad() && !valueWeights.requires_grad() &&
                !keyGamma.requires_grad() && !queryGamma.requires_grad() && !postGamma.requires_grad() &&
            (!blockPostGamma.has_value() || !blockPostGamma->requires_grad()),
            "npu_pangu_engram_mhc is forward-only; backward is not registered"
        );
    }
    at::AutoDispatchBelowAutograd guard;
    static auto op =
        c10::Dispatcher::singleton().findSchemaOrThrow("custom::npu_pangu_engram_mhc", "").typed<decltype(Run)>();
    return op.call(
        residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma,
        blockPostGamma, epsilon
    );
}

} // namespace custom::pangu_engram_mhc

TORCH_LIBRARY_IMPL(custom, PrivateUse1, m)
{
    m.impl("npu_pangu_engram_mhc", &custom::pangu_engram_mhc::Run);
}
TORCH_LIBRARY_IMPL(custom, AutogradPrivateUse1, m)
{
    m.impl("npu_pangu_engram_mhc", &custom::pangu_engram_mhc::Autograd);
}
TORCH_LIBRARY_IMPL(custom, Meta, m)
{
    m.impl("npu_pangu_engram_mhc", &custom::pangu_engram_mhc::Meta);
}
TORCH_LIBRARY_FRAGMENT(custom, m)
{
    m.def("npu_pangu_engram_mhc(Tensor residual_in, Tensor h_out, Tensor h_post, Tensor h_res, Tensor memory, "
          "Tensor key_weights, Tensor value_weights, Tensor key_gamma, Tensor query_gamma, Tensor post_gamma, "
          "Tensor? block_post_gamma=None, "
          "float epsilon=1e-6) -> Tensor");
}
