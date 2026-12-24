/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PANGU_ENGRAM_MHC_OP_API_H
#define PANGU_ENGRAM_MHC_OP_API_H

#include "opdev/op_executor.h"

namespace PanguEngramMhcl0op {

bool PanguEngramMhc(
    const aclTensor* residualIn, const aclTensor* hOut, const aclTensor* hPost, const aclTensor* hRes,
    const aclTensor* memory, const aclTensor* keyWeights, const aclTensor* valueWeights, const aclTensor* keyGamma,
    const aclTensor* queryGamma, const aclTensor* postGamma, const aclTensor* blockPostGamma, double epsilon,
    aclTensor* residualOut,
    aclOpExecutor* executor
);

} // namespace PanguEngramMhcl0op

#endif // PANGU_ENGRAM_MHC_OP_API_H
