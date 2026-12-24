# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License for the specific language governing permissions and limitations under the License.

if(NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    list(REMOVE_ITEM OP_LIST pangu_gemm_syrk)
    list(REMOVE_ITEM OP_DIR_LIST "${CMAKE_CURRENT_SOURCE_DIR}")
    set(OP_LIST "${OP_LIST}" PARENT_SCOPE)
    set(OP_DIR_LIST "${OP_DIR_LIST}" PARENT_SCOPE)
    return()
endif()

set(syrk_compile_options --cce-auto-sync=off -Wno-deprecated-declarations -Werror)
string(REPLACE "," ";" syrk_debug_options "${OP_DEBUG_CONFIG}")
if("sanitizer" IN_LIST syrk_debug_options)
    # Keep event dispatch explicit when msSanitizer instruments the kernel.
    list(PREPEND syrk_compile_options -fno-jump-tables)
endif()

add_ops_compile_options(
    OP_NAME PanguGemmSyrk
    OPTIONS ${syrk_compile_options}
)

set(pangu_gemm_syrk_depends ops-nn/matmul/pangu_gemm_syrk PARENT_SCOPE)

target_sources(op_host_aclnnInner PRIVATE
    op_host/pangu_gemm_syrk_def.cpp
)

target_sources(optiling PRIVATE
    op_host/arch35/pangu_gemm_syrk_tiling.cpp
)

if (NOT BUILD_OPEN_PROJECT)
    target_sources(opmaster_ct PRIVATE
        op_host/arch35/pangu_gemm_syrk_tiling.cpp
    )
endif ()

target_include_directories(optiling PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch35
    ${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/pkg_inc/op_common/op_host
)

target_sources(opsproto PRIVATE
    op_host/pangu_gemm_syrk_infershape.cpp
)

target_sources(opapi PRIVATE
    op_api/aclnn_pangu_gemm_syrk.cpp
    op_api/pangu_gemm_syrk.cpp
)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_pangu_gemm_syrk.h
    DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL
)

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if (NOT ENABLE_TEST)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif ()
foreach (SUB_DIR ${CURRENT_DIRS})
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif ()
endforeach ()

if (NOT BUILD_OPS_RTY_KERNEL)
    file(GLOB OPAPI_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_api/*.cpp)
    if (OPAPI_SRCS)
        add_opapi_modules()
        target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${OPAPI_SRCS})
    endif ()
endif ()
