/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <tuple>
#include <vector>

#include <torch/library.h>

#include "../../../../csrc_base/ops_common.h"

namespace custom::pangu_engram_mhc_backward {
namespace {

constexpr int64_t kTndRank = 3;
constexpr int64_t kBsndRank = 4;
constexpr int64_t kStreams = 4;
constexpr int64_t kMinMultiple = 256;
constexpr int64_t kMaxHidden = 7168;

using Outputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                           at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

bool HasValue(const c10::optional<at::Tensor>& tensor)
{
    return tensor.has_value() && tensor->defined();
}

void CheckSamePrefix(const at::Tensor& x, const at::Tensor& tensor, int64_t tail, const char* name)
{
    TORCH_CHECK(tensor.dim() == x.dim() - 2 + tail, name, " rank mismatch");
    for (int64_t i = 0; i < x.dim() - 2; ++i) {
        TORCH_CHECK(tensor.sym_size(i) == x.sym_size(i), name, " prefix mismatch");
    }
}

void CheckShape(const at::Tensor& tensor, const std::vector<c10::SymInt>& shape, const char* name)
{
    TORCH_CHECK(tensor.dim() == static_cast<int64_t>(shape.size()), name, " rank mismatch");
    for (size_t i = 0; i < shape.size(); ++i) {
        TORCH_CHECK(tensor.sym_size(static_cast<int64_t>(i)) == shape[i], name, " shape mismatch");
    }
}

void Validate(
    const at::Tensor& x, const at::Tensor& hOut, const at::Tensor& hPost, const at::Tensor& hRes,
    const at::Tensor& memory, const at::Tensor& keyWeights, const at::Tensor& valueWeights,
    const at::Tensor& keyGamma, const at::Tensor& queryGamma, const at::Tensor& postGamma,
    const at::Tensor& dy, const at::Tensor& hidden, const at::Tensor& score, const at::Tensor& gate,
    const at::Tensor& key, const at::Tensor& value, const at::Tensor& mixed, const at::Tensor& delta,
    const c10::optional<at::Tensor>& blockPostGamma)
{
    TORCH_CHECK(x.dim() == kTndRank || x.dim() == kBsndRank, "x must be [T,4,H] or [B,S,4,H]");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be BF16");
    TORCH_CHECK(x.sym_size(-2) == kStreams, "x must have four streams");
    const auto tokens = x.dim() == kTndRank ? x.sym_size(0) : x.sym_size(0) * x.sym_size(1);
    const auto hiddenSize = x.sym_size(-1);
    TORCH_CHECK(tokens > 0 && tokens % kMinMultiple == 0, "flattened token count must be a positive multiple of 256");
    TORCH_CHECK(hiddenSize > 0 && hiddenSize <= kMaxHidden && hiddenSize % kMinMultiple == 0,
                "hidden size must be a positive multiple of 256 and no larger than 7168");

    CheckSamePrefix(x, hOut, 1, "h_out");
    CheckSamePrefix(x, hPost, 1, "h_post");
    CheckSamePrefix(x, hRes, 2, "h_res");
    CheckSamePrefix(x, dy, 2, "dy");
    CheckSamePrefix(x, hidden, 2, "hidden");
    CheckSamePrefix(x, score, 1, "score");
    CheckSamePrefix(x, gate, 1, "gate");
    CheckSamePrefix(x, key, 2, "key");
    CheckSamePrefix(x, value, 1, "value");
    CheckSamePrefix(x, mixed, 2, "mixed");
    CheckSamePrefix(x, delta, 2, "delta");

    TORCH_CHECK(hOut.sym_size(-1) == hiddenSize && hPost.sym_size(-1) == kStreams,
                "mHC vector shape mismatch");
    TORCH_CHECK(hRes.sym_size(-2) == kStreams && hRes.sym_size(-1) == kStreams,
                "h_res must have shape [...,4,4]");
    TORCH_CHECK(dy.sym_size(-2) == kStreams && dy.sym_size(-1) == hiddenSize,
                "dy shape mismatch");
    TORCH_CHECK(hidden.sym_size(-2) == kStreams && hidden.sym_size(-1) == hiddenSize,
                "hidden shape mismatch");
    TORCH_CHECK(key.sym_size(-2) == kStreams && key.sym_size(-1) == hiddenSize,
                "key shape mismatch");
    TORCH_CHECK(delta.sym_size(-2) == kStreams && delta.sym_size(-1) == hiddenSize,
                "delta shape mismatch");
    TORCH_CHECK(score.sym_size(-1) == kStreams && gate.sym_size(-1) == kStreams,
                "score/gate shape mismatch");
    TORCH_CHECK(value.sym_size(-1) == hiddenSize, "value shape mismatch");
    TORCH_CHECK(mixed.sym_size(-2) == kStreams && mixed.sym_size(-1) == hiddenSize,
                "mixed shape mismatch");

    TORCH_CHECK(hOut.scalar_type() == at::kBFloat16 && dy.scalar_type() == at::kBFloat16 &&
                    hidden.scalar_type() == at::kBFloat16 && key.scalar_type() == at::kBFloat16 &&
                    delta.scalar_type() == at::kBFloat16 && value.scalar_type() == at::kBFloat16,
                "h_out, dy, hidden, key, value and delta must be BF16");
    TORCH_CHECK(hPost.scalar_type() == at::kFloat && hRes.scalar_type() == at::kFloat,
                "h_post and h_res must be FP32");
    TORCH_CHECK(score.scalar_type() == at::kFloat && gate.scalar_type() == at::kFloat,
                "score and gate must be FP32");
    TORCH_CHECK(mixed.scalar_type() == (HasValue(blockPostGamma) ? at::kFloat : at::kBFloat16),
                "mixed dtype must be FP32 with block_post_gamma and BF16 otherwise");
    TORCH_CHECK(keyGamma.scalar_type() == at::kBFloat16 && queryGamma.scalar_type() == at::kBFloat16,
                "key_gamma and query_gamma must be BF16");
    TORCH_CHECK(postGamma.scalar_type() == at::kBFloat16 || postGamma.scalar_type() == at::kFloat,
                "post_gamma must be BF16 or FP32");

    const auto memoryWidth = memory.sym_size(-1);
    TORCH_CHECK(memoryWidth > 0 && memoryWidth % kMinMultiple == 0, "memory width must be a positive multiple of 256");
    TORCH_CHECK(memory.scalar_type() == at::kBFloat16 || memory.scalar_type() == at::kFloat8_e4m3fn,
                "memory must be BF16 or FP8 E4M3FN");
    TORCH_CHECK(keyWeights.scalar_type() == memory.scalar_type() && valueWeights.scalar_type() == memory.scalar_type(),
                "memory, key_weights and value_weights must use one projection dtype");
    CheckSamePrefix(x, memory, 1, "memory");
    TORCH_CHECK(keyWeights.dim() == 3 && keyWeights.sym_size(0) == kStreams &&
                    keyWeights.sym_size(1) == memoryWidth && keyWeights.sym_size(2) == hiddenSize,
                "key_weights shape mismatch");
    TORCH_CHECK(valueWeights.dim() == 2 && valueWeights.sym_size(0) == memoryWidth &&
                    valueWeights.sym_size(1) == hiddenSize,
                "value_weights shape mismatch");
    TORCH_CHECK(keyGamma.dim() == 2 && keyGamma.sym_size(0) == kStreams && keyGamma.sym_size(1) == hiddenSize &&
                    queryGamma.dim() == 2 && queryGamma.sym_size(0) == kStreams && queryGamma.sym_size(1) == hiddenSize,
                "key_gamma/query_gamma shape mismatch");
    TORCH_CHECK(postGamma.dim() == 1 && postGamma.sym_size(0) == hiddenSize, "post_gamma shape mismatch");
    if (HasValue(blockPostGamma)) {
        TORCH_CHECK(blockPostGamma->scalar_type() == at::kFloat && blockPostGamma->dim() == 1 &&
                        blockPostGamma->sym_size(0) == kStreams * hiddenSize,
                    "block_post_gamma must be FP32 [4H]");
    }

    for (const auto* tensor : {&hOut, &hPost, &hRes, &memory, &keyWeights, &valueWeights, &keyGamma,
                               &queryGamma, &postGamma, &dy, &hidden, &score, &gate, &key, &value, &mixed, &delta}) {
        TORCH_CHECK(tensor->device() == x.device(), "all tensors must be on the same device");
    }
    if (HasValue(blockPostGamma)) {
        TORCH_CHECK(blockPostGamma->device() == x.device(), "block_post_gamma must be on the same device");
    }
}

Outputs AllocateOutputs(
    const at::Tensor& x, const at::Tensor& hOut, const at::Tensor& hPost, const at::Tensor& hRes,
    const at::Tensor& memory, const at::Tensor& keyWeights, const at::Tensor& valueWeights,
    const at::Tensor& keyGamma, const at::Tensor& queryGamma, const at::Tensor& postGamma,
    const c10::optional<at::Tensor>& blockPostGamma)
{
    auto gradX = at::empty_symint(x.sym_sizes(), x.options());
    auto gradHOut = at::empty_symint(hOut.sym_sizes(), hOut.options());
    auto gradHPost = at::empty_symint(hPost.sym_sizes(), hPost.options());
    auto gradHRes = at::empty_symint(hRes.sym_sizes(), hRes.options());
    auto bf16MemoryOptions = memory.options().dtype(at::kBFloat16);
    auto bf16KeyOptions = keyWeights.options().dtype(at::kBFloat16);
    auto bf16ValueOptions = valueWeights.options().dtype(at::kBFloat16);
    auto gradMemory = at::empty_symint(memory.sym_sizes(), bf16MemoryOptions);
    auto gradKeyWeights = at::empty_symint(keyWeights.sym_sizes(), bf16KeyOptions);
    auto gradValueWeights = at::empty_symint(valueWeights.sym_sizes(), bf16ValueOptions);
    auto gradKeyGamma = at::empty_symint(keyGamma.sym_sizes(), keyGamma.options());
    auto gradQueryGamma = at::empty_symint(queryGamma.sym_sizes(), queryGamma.options());
    auto gradPostGamma = at::empty_symint(postGamma.sym_sizes(), postGamma.options());
    auto gradBlockPostGamma = HasValue(blockPostGamma) ? at::empty_symint(blockPostGamma->sym_sizes(), blockPostGamma->options())
                                                        : at::empty({0}, x.options().dtype(at::kFloat));
    return std::make_tuple(gradX, gradHOut, gradHPost, gradHRes, gradMemory, gradKeyWeights, gradValueWeights,
                           gradKeyGamma, gradQueryGamma, gradPostGamma, gradBlockPostGamma);
}

Outputs Run(
    const at::Tensor& x, const at::Tensor& hOut, const at::Tensor& hPost, const at::Tensor& hRes,
    const at::Tensor& memory, const at::Tensor& keyWeights, const at::Tensor& valueWeights,
    const at::Tensor& keyGamma, const at::Tensor& queryGamma, const at::Tensor& postGamma,
    const at::Tensor& dy, const at::Tensor& hidden, const at::Tensor& score, const at::Tensor& gate,
    const at::Tensor& key, const at::Tensor& value, const at::Tensor& mixed, const at::Tensor& delta,
    const c10::optional<at::Tensor>& blockPostGamma)
{
    Validate(x, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma, dy, hidden,
             score, gate, key, value, mixed, delta, blockPostGamma);
    auto outputs = AllocateOutputs(x, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma,
                                   postGamma, blockPostGamma);
    EXEC_NPU_CMD(
        aclnnPanguEngramMhcBackward, x, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma,
        postGamma, dy, hidden, score, gate, key, value, mixed, delta, blockPostGamma, std::get<0>(outputs),
        std::get<1>(outputs), std::get<2>(outputs), std::get<3>(outputs), std::get<4>(outputs), std::get<5>(outputs),
        std::get<6>(outputs), std::get<7>(outputs), std::get<8>(outputs), std::get<9>(outputs), std::get<10>(outputs)
    );
    return outputs;
}

Outputs Meta(
    const at::Tensor& x, const at::Tensor& hOut, const at::Tensor& hPost, const at::Tensor& hRes,
    const at::Tensor& memory, const at::Tensor& keyWeights, const at::Tensor& valueWeights,
    const at::Tensor& keyGamma, const at::Tensor& queryGamma, const at::Tensor& postGamma,
    const at::Tensor& dy, const at::Tensor& hidden, const at::Tensor& score, const at::Tensor& gate,
    const at::Tensor& key, const at::Tensor& value, const at::Tensor& mixed, const at::Tensor& delta,
    const c10::optional<at::Tensor>& blockPostGamma)
{
    Validate(x, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma, dy, hidden,
             score, gate, key, value, mixed, delta, blockPostGamma);
    return AllocateOutputs(x, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma,
                           blockPostGamma);
}

} // namespace

TORCH_LIBRARY_IMPL(custom, PrivateUse1, m)
{
    m.impl("npu_pangu_engram_mhc_backward", &Run);
}

TORCH_LIBRARY_IMPL(custom, Meta, m)
{
    m.impl("npu_pangu_engram_mhc_backward", &Meta);
}

TORCH_LIBRARY_FRAGMENT(custom, m)
{
    m.def(
        "npu_pangu_engram_mhc_backward(Tensor x, Tensor h_out, Tensor h_post, Tensor h_res, Tensor memory, "
        "Tensor key_weights, Tensor value_weights, Tensor key_gamma, Tensor query_gamma, Tensor post_gamma, "
        "Tensor dy, Tensor hidden, Tensor score, Tensor gate, Tensor key, Tensor value, Tensor mixed, Tensor delta, "
        "Tensor? block_post_gamma=None) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, "
        "Tensor, Tensor)"
    );
}

} // namespace custom::pangu_engram_mhc_backward
