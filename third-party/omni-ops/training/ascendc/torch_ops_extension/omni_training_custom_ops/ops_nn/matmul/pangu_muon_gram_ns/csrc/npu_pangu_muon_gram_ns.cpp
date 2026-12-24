/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <algorithm>

#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include "../../../../csrc_base/ops_common.h"

namespace custom {
namespace {

constexpr int64_t MIN_RANK = 2;
constexpr int64_t MAX_RANK = 8;
constexpr int64_t MAX_BATCH = 65535;
constexpr int64_t MATRIX_DIM_ALIGN = 64;
constexpr int64_t MAX_MATRIX_DIM = 65408;
constexpr std::uintptr_t ADDRESS_ALIGN_BYTES = 32;

struct MuonGramNsSpec {
    int64_t batch = 1;
    int64_t k = 0;
    int64_t m = 0;
    bool isWide = false;
    bool isTall = false;
    at::IntArrayRef origSizes;
};

MuonGramNsSpec CheckMuonGramNsInput(const at::Tensor& g)
{
    TORCH_CHECK(g.defined(), "PanguMuonGramNs input g must be defined");
    TORCH_CHECK(g.layout() == at::kStrided, "PanguMuonGramNs requires a strided tensor");
    TORCH_CHECK(g.scalar_type() == at::kBFloat16, "PanguMuonGramNs input g must be bfloat16, got ", g.scalar_type());

    const int64_t rank = g.dim();
    TORCH_CHECK(rank >= MIN_RANK && rank <= MAX_RANK, "PanguMuonGramNs input rank must be in [", MIN_RANK, ", ",
                MAX_RANK, "], got ", rank);

    MuonGramNsSpec spec;
    spec.origSizes = g.sizes();

    for (int64_t i = 0; i < rank - 2; ++i) {
        const int64_t dim = g.size(i);
        TORCH_CHECK(dim > 0, "PanguMuonGramNs does not support empty input, got dim[", i, "]=", dim);
        TORCH_CHECK(spec.batch <= MAX_BATCH / dim, "PanguMuonGramNs leading batch product must be in [1, ", MAX_BATCH,
                    "]");
        spec.batch *= dim;
    }

    const int64_t rows = g.size(rank - 2);
    const int64_t cols = g.size(rank - 1);
    TORCH_CHECK(rows > 0 && cols > 0, "PanguMuonGramNs last two dims must be positive, got [", rows, ", ", cols, "]");
    TORCH_CHECK(rows <= MAX_MATRIX_DIM && cols <= MAX_MATRIX_DIM,
                "PanguMuonGramNs last two dims must be <= ", MAX_MATRIX_DIM, ", got [", rows, ", ", cols, "]");
    TORCH_CHECK((rows % MATRIX_DIM_ALIGN) == 0 && (cols % MATRIX_DIM_ALIGN) == 0,
                "PanguMuonGramNs last two dims must be multiples of ", MATRIX_DIM_ALIGN, ", got [", rows, ", ", cols,
                "]");

    spec.isWide = rows < cols;
    spec.isTall = rows > cols;
    spec.m = std::min(rows, cols);
    spec.k = std::max(rows, cols);
    return spec;
}

at::Tensor EnsureContiguousAligned32(const at::Tensor& tensor)
{
    at::Tensor out = tensor.contiguous();
    if (reinterpret_cast<std::uintptr_t>(out.data_ptr()) % ADDRESS_ALIGN_BYTES != 0) {
        out = out.clone(at::MemoryFormat::Contiguous);
    }
    return out;
}

at::Tensor RestoreOutputView(const at::Tensor& physY, const MuonGramNsSpec& spec)
{
    if (spec.m == spec.k) {
        return physY.view(spec.origSizes);
    }
    // The model restores a tall input as a transposed view of a dense [M, K] result.
    const auto logical = physY.transpose(-2, -1).contiguous();
    if (!spec.isTall) {
        return logical.view(spec.origSizes);
    }
    auto sizes = spec.origSizes.vec();
    std::swap(sizes[sizes.size() - 2], sizes.back());
    return logical.view(sizes).transpose(-2, -1);
}

at::Tensor npu_pangu_muon_gram_ns(const at::Tensor& g)
{
    const MuonGramNsSpec spec = CheckMuonGramNsInput(g);
    const c10_npu::NPUGuard guard(g.device());
    const at::Tensor oriented = spec.isWide ? g.transpose(-2, -1) : g;
    const at::Tensor physG = EnsureContiguousAligned32(oriented).reshape({spec.batch, spec.k, spec.m});
    at::Tensor physY = at::empty({spec.batch, spec.k, spec.m}, g.options().dtype(at::kBFloat16));
    EXEC_NPU_CMD(aclnnPanguMuonGramNs, physG, physY);
    return RestoreOutputView(physY, spec);
}

at::Tensor npu_pangu_muon_gram_ns_meta(const at::Tensor& g)
{
    const MuonGramNsSpec spec = CheckMuonGramNsInput(g);
    at::Tensor physY = at::empty({spec.batch, spec.k, spec.m}, g.options().dtype(at::kBFloat16));
    return RestoreOutputView(physY, spec);
}

} // namespace

TORCH_LIBRARY_IMPL(custom, PrivateUse1, m) { m.impl("npu_pangu_muon_gram_ns", &npu_pangu_muon_gram_ns); }

TORCH_LIBRARY_IMPL(custom, Meta, m) { m.impl("npu_pangu_muon_gram_ns", &npu_pangu_muon_gram_ns_meta); }

} // namespace custom
