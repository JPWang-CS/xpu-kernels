/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

// Assign consecutive cores to the same output column within the ready band.
// The last group may contain fewer than eight row tiles.
__aicore__ inline uint32_t GroupPanel(uint32_t task, uint32_t rows, uint32_t cols)
{
    const uint32_t first = (task / (8U * cols)) * 8U;
    const uint32_t height = rows - first < 8U ? rows - first : 8U;
    const uint32_t local = task - first * cols;
    return (first + local % height) * cols + local / height;
}
