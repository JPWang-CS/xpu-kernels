/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_PANGU_ENGRAM_MHC_BACKWARD_H
#define ACLNN_PANGU_ENGRAM_MHC_BACKWARD_H

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnPanguEngramMhcBackwardGetWorkspaceSize(
    const aclTensor* x, const aclTensor* hOut, const aclTensor* hPost, const aclTensor* hRes, const aclTensor* memory,
    const aclTensor* keyWeights, const aclTensor* valueWeights, const aclTensor* keyGamma, const aclTensor* queryGamma,
    const aclTensor* postGamma, const aclTensor* dy, const aclTensor* hidden, const aclTensor* score,
    const aclTensor* gate, const aclTensor* key, const aclTensor* value, const aclTensor* mixed, const aclTensor* delta,
    const aclTensor* blockPostGamma, aclTensor* dx, aclTensor* dHOut, aclTensor* dHPost, aclTensor* dHRes,
    aclTensor* dMemory, aclTensor* dKeyWeights, aclTensor* dValueWeights, aclTensor* dKeyGamma, aclTensor* dQueryGamma,
    aclTensor* dPostGamma, aclTensor* dBlockPostGamma, uint64_t* workspaceSize, aclOpExecutor** executor
);

aclnnStatus
aclnnPanguEngramMhcBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_PANGU_ENGRAM_MHC_BACKWARD_H
