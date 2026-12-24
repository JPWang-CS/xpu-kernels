# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

target_sources(op_host_aclnnExc PRIVATE op_host/pangu_muon_gram_ns_def.cpp)
target_sources(opsproto PRIVATE op_host/pangu_muon_gram_ns_infershape.cpp)
target_sources(optiling PRIVATE op_host/pangu_muon_gram_ns_tiling.cpp)

if (NOT BUILD_OPS_RTY_KERNEL)
    target_sources(opapi PRIVATE
        op_api/aclnn_pangu_muon_gram_ns.cpp
        op_api/pangu_muon_gram_ns.cpp
    )
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_pangu_muon_gram_ns.h
            DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL
    )
endif()

if (ENABLE_TEST)
    if (UT_TEST_ALL OR OP_API_UT)
        add_opapi_modules()
        target_sources(${OPHOST_NAME}_opapi_obj PRIVATE
            op_api/aclnn_pangu_muon_gram_ns.cpp
            op_api/pangu_muon_gram_ns.cpp
        )
    endif()
    add_subdirectory(tests)
endif()
