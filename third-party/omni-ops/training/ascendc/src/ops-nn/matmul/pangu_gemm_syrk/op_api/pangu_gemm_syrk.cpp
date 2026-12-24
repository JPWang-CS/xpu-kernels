/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#include "pangu_gemm_syrk.h"

#include <cstdint>

#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

namespace l0op {
OP_TYPE_REGISTER(PanguGemmSyrk);

aclTensor* PanguGemmSyrk(const aclTensor* inputMatrix, const aclTensor* residualMatrix, aclTensor* outputMatrix,
                         bool transposeA, bool assumeSymmetricA, float alpha, float beta, bool sameView, bool inplace,
                         aclOpExecutor* executor)
{
    (void)executor;
    L0_DFX(PanguGemmSyrk, inputMatrix, residualMatrix, outputMatrix, transposeA, assumeSymmetricA, alpha, beta,
           sameView, inplace);
    const auto status = ADD_TO_LAUNCHER_LIST_AICORE(
        PanguGemmSyrk, OP_INPUT(inputMatrix, residualMatrix), OP_OUTPUT(outputMatrix),
        OP_ATTR(transposeA, assumeSymmetricA, alpha, beta, sameView, inplace));
    if (status != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR,
                "PanguGemmSyrk expected ACLNN_SUCCESS from the AICore launcher, actual status=%d.",
                static_cast<int32_t>(status));
        return nullptr;
    }
    return outputMatrix;
}
} // namespace l0op
