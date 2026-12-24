/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_pangu_engram_mhc_backward.h"

#include <array>
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "pangu_engram_mhc_backward.h"

using namespace op;

namespace {
constexpr size_t kRequired = 18;
constexpr size_t kOptional = 18;
constexpr size_t kGrads = 11;
constexpr size_t kBlockGrad = 10;
constexpr size_t kMemory = 4;
constexpr size_t kValueWeights = 6;
using Inputs = std::array<const aclTensor*, kRequired + 1>;
using Outputs = std::array<aclTensor*, kGrads>;

aclnnStatus CheckOutputs(const Inputs& inputs, const Outputs& outputs)
{
    for (size_t i = 0; i < kGrads; ++i) {
        const auto* output = outputs[i];
        CHECK_RET(output != nullptr, ACLNN_ERR_PARAM_NULLPTR);
        CHECK_RET(!op::IsPrivateFormat(output->GetViewFormat()) && op::IsContiguous(output), ACLNN_ERR_PARAM_INVALID);
        const auto* input = inputs[i == kBlockGrad ? kOptional : i];
        if (input == nullptr) {
            const auto& empty = output->GetViewShape();
            CHECK_RET(
                i == kBlockGrad && empty.GetDimNum() == 1 && empty.GetDim(0) == 0 &&
                    output->GetDataType() == DataType::DT_FLOAT,
                ACLNN_ERR_PARAM_INVALID
            );
            continue;
        }
        const auto dtype = i >= kMemory && i <= kValueWeights ? DataType::DT_BF16 : input->GetDataType();
        CHECK_RET(
            output->GetViewShape() == input->GetViewShape() && output->GetDataType() == dtype, ACLNN_ERR_PARAM_INVALID
        );
    }
    return ACLNN_SUCCESS;
}
} // namespace

extern "C" {
aclnnStatus aclnnPanguEngramMhcBackwardGetWorkspaceSize(
    const aclTensor* x, const aclTensor* hOut, const aclTensor* hPost, const aclTensor* hRes, const aclTensor* memory,
    const aclTensor* keyWeights, const aclTensor* valueWeights, const aclTensor* keyGamma, const aclTensor* queryGamma,
    const aclTensor* postGamma, const aclTensor* dy, const aclTensor* hidden, const aclTensor* score,
    const aclTensor* gate, const aclTensor* key, const aclTensor* value, const aclTensor* mixed, const aclTensor* delta,
    const aclTensor* blockPostGamma, aclTensor* dx, aclTensor* dHOut, aclTensor* dHPost, aclTensor* dHRes,
    aclTensor* dMemory, aclTensor* dKeyWeights, aclTensor* dValueWeights, aclTensor* dKeyGamma, aclTensor* dQueryGamma,
    aclTensor* dPostGamma, aclTensor* dBlockPostGamma, uint64_t* workspaceSize, aclOpExecutor** executor
)
{
    L2_DFX_PHASE_1(
        aclnnPanguEngramMhcBackward,
        DFX_IN(
            x, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma, dy, hidden, score,
            gate, key, value, mixed, delta, blockPostGamma
        ),
        DFX_OUT(
            dx, dHOut, dHPost, dHRes, dMemory, dKeyWeights, dValueWeights, dKeyGamma, dQueryGamma, dPostGamma,
            dBlockPostGamma
        )
    );
    CHECK_RET(workspaceSize != nullptr && executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    Inputs inputs = {x,  hOut,   hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma,    postGamma,
                     dy, hidden, score, gate, key,    value,      mixed,        delta,    blockPostGamma};
    const Outputs outputs = {dx,        dHOut,       dHPost,     dHRes,          dMemory, dKeyWeights, dValueWeights,
                             dKeyGamma, dQueryGamma, dPostGamma, dBlockPostGamma};
    for (size_t i = 0; i < kRequired; ++i) {
        CHECK_RET(inputs[i] != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    }
    const aclnnStatus status = CheckOutputs(inputs, outputs);
    CHECK_RET(status == ACLNN_SUCCESS, status);
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    for (auto& tensor : inputs) {
        if (tensor != nullptr) {
            CHECK_RET(!op::IsPrivateFormat(tensor->GetViewFormat()), ACLNN_ERR_PARAM_INVALID);
            tensor = l0op::Contiguous(tensor, uniqueExecutor.get());
            CHECK_RET(tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    CHECK_RET(
        PanguEngramMhcBackwardL0::PanguEngramMhcBackward(
            inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], inputs[7], inputs[8],
            inputs[9], inputs[10], inputs[11], inputs[12], inputs[13], inputs[14], inputs[15], inputs[16], inputs[17],
            inputs[18], dx, dHOut, dHPost, dHRes, dMemory, dKeyWeights, dValueWeights, dKeyGamma, dQueryGamma,
            dPostGamma, dBlockPostGamma, uniqueExecutor.get()
        ),
        ACLNN_ERR_INNER_NULLPTR
    );
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus
aclnnPanguEngramMhcBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnPanguEngramMhcBackward);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
} // extern "C"
