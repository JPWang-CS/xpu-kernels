/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../pangu_engram_mhc_backward_tiling.h"

#include "register/op_def_registry.h"
#include "tiling_base.h"
#include "tiling_templates_registry.h"

namespace optiling {

static ge::graphStatus TilingForPanguEngramMhcBackward(gert::TilingContext* context)
{
    return AiInfraOps::Transformer::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepareForPanguEngramMhcBackward(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(PanguEngramMhcBackward)
    .Tiling(TilingForPanguEngramMhcBackward)
    .TilingParse<PanguEngramMhcBackwardCompileInfo>(TilingPrepareForPanguEngramMhcBackward);

} // namespace optiling
