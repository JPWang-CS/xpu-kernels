/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pangu_engram_mhc.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace PanguEngramMhcl0op {

OP_TYPE_REGISTER(PanguEngramMhc);

bool PanguEngramMhc(
    const aclTensor* residualIn, const aclTensor* hOut, const aclTensor* hPost, const aclTensor* hRes,
    const aclTensor* memory, const aclTensor* keyWeights, const aclTensor* valueWeights, const aclTensor* keyGamma,
    const aclTensor* queryGamma, const aclTensor* postGamma, const aclTensor* blockPostGamma, const double epsilon,
    aclTensor* residualOut,
    aclOpExecutor* executor
)
{
    L0_DFX(
        PanguEngramMhc, residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma,
        postGamma, blockPostGamma, epsilon, residualOut
    );
    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        PanguEngramMhc,
        OP_INPUT(
            residualIn, hOut, hPost, hRes, memory, keyWeights, valueWeights, keyGamma, queryGamma, postGamma,
            blockPostGamma
        ),
        OP_OUTPUT(residualOut), OP_ATTR(static_cast<float>(epsilon))
    );
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(
            static_cast<int32_t>(ret), "PanguEngramMhc launcher failed: actual=%d, expected=%d(ACLNN_SUCCESS)",
            static_cast<int32_t>(ret), static_cast<int32_t>(ACLNN_SUCCESS)
        );
        return false;
    }
    return true;
}

} // namespace PanguEngramMhcl0op
