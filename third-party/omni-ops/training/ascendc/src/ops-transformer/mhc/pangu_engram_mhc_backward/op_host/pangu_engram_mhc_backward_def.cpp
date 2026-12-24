/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"

namespace ops {
class PanguEngramMhcBackward : public OpDef {
  public:
    explicit PanguEngramMhcBackward(const char* name) : OpDef(name)
    {
        const auto fixedBf16 = {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
                                ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
        const auto fixedFp32 = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const auto memoryDtype = {ge::DT_BF16,          ge::DT_BF16,          ge::DT_BF16,
                                  ge::DT_BF16,          ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN,
                                  ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN};
        const auto pgDtype = {ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT,
                              ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT};
        const auto mixedDtype = {ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT,
                                 ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT};
        const auto nd8 = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                          ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("x").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8).AutoContiguous();
        this->Input("h_out").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8).AutoContiguous(
        );
        this->Input("h_post")
            .ParamType(REQUIRED)
            .DataType(fixedFp32)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Input("h_res").ParamType(REQUIRED).DataType(fixedFp32).Format(nd8).UnknownShapeFormat(nd8).AutoContiguous(
        );
        this->Input("memory")
            .ParamType(REQUIRED)
            .DataType(memoryDtype)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Input("key_weights")
            .ParamType(REQUIRED)
            .DataType(memoryDtype)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Input("value_weights")
            .ParamType(REQUIRED)
            .DataType(memoryDtype)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Input("key_gamma")
            .ParamType(REQUIRED)
            .DataType(fixedBf16)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Input("query_gamma")
            .ParamType(REQUIRED)
            .DataType(fixedBf16)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Input("post_gamma")
            .ParamType(REQUIRED)
            .DataType(pgDtype)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Input("dy").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8).AutoContiguous();
        this->Input("hidden")
            .ParamType(REQUIRED)
            .DataType(fixedBf16)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Input("score").ParamType(REQUIRED).DataType(fixedFp32).Format(nd8).UnknownShapeFormat(nd8).AutoContiguous(
        );
        this->Input("gate").ParamType(REQUIRED).DataType(fixedFp32).Format(nd8).UnknownShapeFormat(nd8).AutoContiguous(
        );
        this->Input("key").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8).AutoContiguous();
        this->Input("value").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8).AutoContiguous(
        );
        this->Input("mixed")
            .ParamType(REQUIRED)
            .DataType(mixedDtype)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Input("delta").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8).AutoContiguous(
        );
        this->Input("block_post_gamma")
            .ParamType(OPTIONAL)
            .DataType(fixedFp32)
            .Format(nd8)
            .UnknownShapeFormat(nd8)
            .AutoContiguous();
        this->Output("dx").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_h_out").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_h_post").ParamType(REQUIRED).DataType(fixedFp32).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_h_res").ParamType(REQUIRED).DataType(fixedFp32).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_memory").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_key_weights").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_value_weights").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_key_gamma").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_query_gamma").ParamType(REQUIRED).DataType(fixedBf16).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_post_gamma").ParamType(REQUIRED).DataType(pgDtype).Format(nd8).UnknownShapeFormat(nd8);
        this->Output("d_block_post_gamma").ParamType(REQUIRED).DataType(fixedFp32).Format(nd8).UnknownShapeFormat(nd8);
        OpAICoreConfig cfg;
        cfg.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "pangu_engram_mhc_backward");
        this->AICore().AddConfig("ascend950", cfg);
    }
};
OP_ADD(PanguEngramMhcBackward);
} // namespace ops
