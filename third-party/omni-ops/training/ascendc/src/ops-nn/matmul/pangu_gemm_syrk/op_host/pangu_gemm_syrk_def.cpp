/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#include "register/op_def_registry.h"

namespace ops {
class PanguGemmSyrk : public OpDef {
public:
    explicit PanguGemmSyrk(const char* name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> dataTypes{ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT};
        const std::initializer_list<ge::Format> formats{ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        OpAICoreConfig config950;
        config950.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true);
        config950.Input("a").ParamType(REQUIRED).DataType(dataTypes).Format(formats).UnknownShapeFormat(formats);
        config950.Input("c").ParamType(OPTIONAL).DataType(dataTypes).Format(formats).UnknownShapeFormat(formats);
        config950.Output("out").ParamType(REQUIRED).DataType(dataTypes).Format(formats).UnknownShapeFormat(formats);

        this->Attr("transpose_a").AttrType(OPTIONAL).Bool(false);
        this->Attr("assume_symmetric_a").AttrType(OPTIONAL).Bool(false);
        this->Attr("alpha").AttrType(OPTIONAL).Float(1.0f);
        this->Attr("beta").AttrType(OPTIONAL).Float(0.0f);
        this->Attr("same_view").AttrType(OPTIONAL).Bool(false);
        this->Attr("inplace").AttrType(OPTIONAL).Bool(false);

        this->AICore().AddConfig("ascend950", config950);
    }
};

OP_ADD(PanguGemmSyrk);
} // namespace ops
