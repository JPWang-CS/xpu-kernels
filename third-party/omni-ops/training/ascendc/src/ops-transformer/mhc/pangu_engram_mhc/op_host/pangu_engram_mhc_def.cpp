/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>

#include "register/op_def_registry.h"

namespace ops {

class PanguEngramMhc : public OpDef {
  public:
    explicit PanguEngramMhc(const char* name) : OpDef(name)
    {
        // Four legal dtype/geometry combinations share one positional API.
        const std::vector<ge::DataType> bf16Four = {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
        const std::vector<ge::DataType> fp32Four = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::vector<ge::DataType> projectionFour = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN
        };
        const std::vector<ge::DataType> postGammaFour = {ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16};
        const std::vector<ge::Format> ndFour = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        this->Input("residual_in")
            .ParamType(REQUIRED)
            .DataType(bf16Four)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("h_out")
            .ParamType(REQUIRED)
            .DataType(bf16Four)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("h_post")
            .ParamType(REQUIRED)
            .DataType(fp32Four)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("h_res")
            .ParamType(REQUIRED)
            .DataType(fp32Four)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("memory")
            .ParamType(REQUIRED)
            .DataType(projectionFour)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("key_weights")
            .ParamType(REQUIRED)
            .DataType(projectionFour)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("value_weights")
            .ParamType(REQUIRED)
            .DataType(projectionFour)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("key_gamma")
            .ParamType(REQUIRED)
            .DataType(bf16Four)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("query_gamma")
            .ParamType(REQUIRED)
            .DataType(bf16Four)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("post_gamma")
            .ParamType(REQUIRED)
            .DataType(postGammaFour)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Input("block_post_gamma")
            .ParamType(OPTIONAL)
            .DataType(fp32Four)
            .Format(ndFour)
            .UnknownShapeFormat(ndFour)
            .AutoContiguous();
        this->Output("residual_out").ParamType(REQUIRED).DataType(bf16Four).Format(ndFour).UnknownShapeFormat(ndFour);

        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6F);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "pangu_engram_mhc");
        this->AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(PanguEngramMhc);

} // namespace ops
