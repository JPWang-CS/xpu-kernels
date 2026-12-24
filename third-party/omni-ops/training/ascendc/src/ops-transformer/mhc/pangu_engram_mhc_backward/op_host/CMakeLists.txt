# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

add_ops_compile_options(OP_NAME PanguEngramMhcBackward COMPUTE_UNIT Ascend950PR_9599
    OPTIONS -mllvm -cce-aicore-dcci-before-kernel-end=false)

set(pangu_engram_mhc_backward_depends ops-transformer/mhc/pangu_engram_mhc_backward PARENT_SCOPE)

target_sources(op_host_aclnnExc PRIVATE pangu_engram_mhc_backward_def.cpp)
target_sources(optiling PRIVATE
    arch35/pangu_engram_mhc_backward_tiling.cpp
    arch35/pangu_engram_mhc_backward_tiling_dispatch.cpp)
if(NOT BUILD_OPEN_PROJECT)
    target_sources(opmaster_ct PRIVATE
        arch35/pangu_engram_mhc_backward_tiling.cpp
        arch35/pangu_engram_mhc_backward_tiling_dispatch.cpp)
    target_include_directories(opmaster_ct PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../common/include/tiling_base)
endif()
target_include_directories(optiling PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../common/include/tiling_base)

target_sources(opsproto PRIVATE arch35/pangu_engram_mhc_backward_infershape.cpp)
target_sources(opapi PRIVATE
    ../op_api/pangu_engram_mhc_backward.cpp
    ../op_api/aclnn_pangu_engram_mhc_backward.cpp)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../op_api/aclnn_pangu_engram_mhc_backward.h
    DESTINATION ${ACLNN_INC_INSTALL_DIR})
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
    DESTINATION ${IMPL_INSTALL_DIR}/ascendc/pangu_engram_mhc_backward
    FILES_MATCHING PATTERN "*.h")

if(NOT BUILD_OPS_RTY_KERNEL AND ENABLE_TEST AND (UT_TEST_ALL OR OP_API_UT))
    add_opapi_modules()
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE
        ../op_api/pangu_engram_mhc_backward.cpp
        ../op_api/aclnn_pangu_engram_mhc_backward.cpp)
    target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../op_api)
endif()
