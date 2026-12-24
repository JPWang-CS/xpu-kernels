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

#include <cstdint>

namespace EngramGeometry {

constexpr uint32_t kMinRows = 1024U;
constexpr uint32_t kMaxRows = 8192U;
constexpr uint32_t kRowAlignment = 256U;
constexpr uint32_t kWaveRowAlignment = 1024U;

// Input contracts. Each score scale is 1 / sqrt(hidden), rounded to FP32.
struct Panel {
    static constexpr uint32_t hidden = 3584U;
    static constexpr uint32_t memoryWidth = 3840U;
    static constexpr float scoreScale = 0.016703827619552612f;
};

struct Wave {
    static constexpr uint32_t hidden = 7168U;
    static constexpr uint32_t memoryWidth = 6144U;
    static constexpr float scoreScale = 0.01181138978153835f;
};

} // namespace EngramGeometry
