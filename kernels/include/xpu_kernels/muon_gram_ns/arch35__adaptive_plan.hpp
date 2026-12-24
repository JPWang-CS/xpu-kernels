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
#include <xpu_kernels/muon_gram_ns/arch35__matmul_cube.hpp>

namespace Adaptive {
using namespace AscendC;
// Count peak per-core multiply work in units of a quarter output tile.
__aicore__ inline int64_t Cost(int rows, int cols, int depth, int cores, bool upper)
{
    const int tile = CubeTile(rows, cols);
    const int n = cols / tile;
    const int tasks = upper ? n * (n + 1) / 2 : rows / tile * n;
    const int extra = tasks % cores;
    const bool split = upper && tile == 256 && extra > 0 && extra <= n;
    const int quarters = 4 * ((tasks + cores - 1) / cores) - (split ? 1 : 0);
    return static_cast<int64_t>(quarters) * tile * tile * depth;
}

struct Plan {
    bool finishFull;
    bool restart;
};

__aicore__ inline Plan Select(int m, int k, int cores)
{
    // Always inspect the spectrum before choosing the exact fallback.
    if (10LL * k <= 21LL * m)
        return {false, true};
    const int64_t initial = Cost(m, m, k, cores, true);
    const int64_t square = Cost(m, m, m, cores, true);
    const int64_t dense = Cost(m, m, m, cores, false);
    const int64_t wide = Cost(k, m, m, cores, false);
    const int64_t normal = 5 * (initial + square + wide);
    // The first Gram and its square have already completed at spectrum selection.
    const int64_t remaining = 12 * square + 4 * dense + wide;
    return {10 * remaining < 9 * normal, false};
}
} // namespace Adaptive
