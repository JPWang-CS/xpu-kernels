/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pangu_engram_mhc_backward.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace PanguEngramMhcBackwardL0 {
OP_TYPE_REGISTER(PanguEngramMhcBackward);

bool PanguEngramMhcBackward(
    const aclTensor* x, const aclTensor* hOut, const aclTensor* hPost, const aclTensor* hRes, const aclTensor* memory,
    const aclTensor* keyWeights, const aclTensor* valueWeights, const aclTensor* keyGamma, const aclTensor* queryGamma,
    const aclTensor* postGamma, const aclTensor* dy, const aclTensor* hidden, const aclTensor* score,
    const aclTensor* gate, const aclTensor* key, const aclTensor* value, const aclTensor* mixed, const aclTensor* delta,
    const aclTensor* blockPostGamma, aclTensor* dx, aclTensor* dHOut, aclTensor* dHPost, aclTensor* dHRes,
    aclTensor* dMemory, aclTensor* dKeyWeights, aclTensor* dValueWeights, aclTensor* dKeyGamma, aclTensor* dQueryGamma,
    aclTensor* dPostGamma, aclTensor* dBlockPostGamma, aclOpExecutor* executor
)
{
    L0_DFX(
        PanguEngramMhcBackward, x, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma,
        dy, hidden, score, gate, key, value, mixed, delta, blockPostGamma, dx, dHOut, dHPost, dHRes, dMemory,
        dKeyWeights, dValueWeights, dKeyGamma, dQueryGamma, dPostGamma, dBlockPostGamma
    );
    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        PanguEngramMhcBackward,
        OP_INPUT(
            x, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma, dy, hidden, score,
            gate, key, value, mixed, delta, blockPostGamma
        ),
        OP_OUTPUT(
            dx, dHOut, dHPost, dHRes, dMemory, dKeyWeights, dValueWeights, dKeyGamma, dQueryGamma, dPostGamma,
            dBlockPostGamma
        ),
        OP_ATTR()
    );
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(static_cast<int32_t>(ret), "PanguEngramMhcBackward launcher failed: %d", static_cast<int32_t>(ret));
        return false;
    }
    return true;
}
} // namespace PanguEngramMhcBackwardL0
