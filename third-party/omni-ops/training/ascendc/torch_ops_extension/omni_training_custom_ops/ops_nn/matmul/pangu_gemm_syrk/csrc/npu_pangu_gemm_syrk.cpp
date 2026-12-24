/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#include <c10/core/InferenceMode.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>
#include <utility>

#include "../../../../csrc_base/ops_common.h"

namespace custom {
constexpr int64_t kMatrixRank = 2;
constexpr int64_t kBatchedMatrixRank = 3;
constexpr uint64_t kCacheKeyVersion = 4;
constexpr uint64_t kTagOriginalTranspose = 1ULL << 8;
constexpr uint64_t kTagCanonicalTransposeView = 1ULL << 9;
constexpr uint64_t kTagCanonicalInputCopy = 1ULL << 10;
constexpr uint64_t kTagSameView = 1ULL << 11;
constexpr uint64_t kTagInplace = 1ULL << 12;
constexpr uint64_t kTagResidualPresent = 1ULL << 13;
constexpr uint64_t kTagResidualCanonicalCopy = 1ULL << 14;
constexpr uint64_t kTagCanonicalSameView = 1ULL << 17;

enum class PanguScalarRole : uint8_t { Alpha = 0, Beta = 1 };

struct PanguScalarArg {
    float value;
    PanguScalarRole role;
    uint64_t relationTag = 0;
};

void AddParamToBuf(const PanguScalarArg& argument)
{
    // Tensor descriptors alone cannot distinguish a shared A/C view from independent matrices.
    if (argument.role == PanguScalarRole::Alpha) {
        ::AddParamToBuf(kCacheKeyVersion);
        ::AddParamToBuf(argument.relationTag);
    }
    const auto role = static_cast<uint64_t>(argument.role);
    ::AddParamToBuf(role);
    ::AddParamToBuf(argument.value);
}

void AddParamToBufV3(const PanguScalarArg& argument) { AddParamToBuf(argument); }

aclScalar* MakeAclFloatScalar(const PanguScalarArg& argument)
{
    static const auto aclCreateScalar = GET_OP_API_FUNC(aclCreateScalar);
    TORCH_CHECK(aclCreateScalar != nullptr, "aclCreateScalar is unavailable");
    auto value = argument.value;
    auto* scalar = aclCreateScalar(&value, ACL_FLOAT);
    TORCH_CHECK(scalar != nullptr, "failed to create FP32 ACL scalar");
    return scalar;
}

aclScalar* ConvertType(const PanguScalarArg& argument) { return MakeAclFloatScalar(argument); }

aclScalar* ConvertTypeV2(const PanguScalarArg& argument) { return MakeAclFloatScalar(argument); }

namespace {
std::vector<c10::SymInt> ValidateAndGetOutputShape(const at::Tensor& inputMatrix,
                                                   const std::optional<at::Tensor>& residualMatrix,
                                                   const at::Scalar& alpha, const at::Scalar& beta, bool transposeA,
                                                   bool assumeSymmetricA, c10::string_view fillMode)
{
    TORCH_CHECK(inputMatrix.dim() == kMatrixRank || inputMatrix.dim() == kBatchedMatrixRank,
                "npu_pangu_gemm_syrk requires a 2D or 3D a");
    TORCH_CHECK(inputMatrix.layout() == at::kStrided &&
                    (inputMatrix.scalar_type() == at::kBFloat16 || inputMatrix.scalar_type() == at::kHalf ||
                     inputMatrix.scalar_type() == at::kFloat),
                "npu_pangu_gemm_syrk requires strided BF16, FP16 or FP32 a");
    TORCH_CHECK(!alpha.isComplex() && !beta.isComplex(), "npu_pangu_gemm_syrk requires real alpha and beta");
    const auto alphaType = alpha.type();
    const auto betaType = beta.type();
    const auto validScalarType = [](at::ScalarType type) {
        return type == at::kBFloat16 || type == at::kHalf || type == at::kFloat || type == at::kDouble;
    };
    TORCH_CHECK(validScalarType(alphaType) && validScalarType(betaType),
                "npu_pangu_gemm_syrk requires BF16, FP16, FP32 or FP64 scalar alpha/beta");
    TORCH_CHECK(fillMode == "full", "npu_pangu_gemm_syrk supports only fill_mode=full");

    auto shape = inputMatrix.sym_sizes().vec();
    const auto rows = shape[shape.size() - (transposeA ? 1 : kMatrixRank)];
    const auto reductionLength = shape[shape.size() - (transposeA ? kMatrixRank : 1)];
    TORCH_CHECK(!assumeSymmetricA || rows == reductionLength, "assume_symmetric_a requires square logical input");
    TORCH_CHECK(residualMatrix.has_value() || beta.toFloat() == 0.0f, "nonzero beta requires c");
    shape[shape.size() - kMatrixRank] = rows;
    shape.back() = rows;
    if (residualMatrix.has_value()) {
        TORCH_CHECK(residualMatrix->layout() == at::kStrided && residualMatrix->device() == inputMatrix.device() &&
                        residualMatrix->scalar_type() == inputMatrix.scalar_type() &&
                        c10::SymIntArrayRef(shape).equals(residualMatrix->sym_sizes()),
                    "c must have the output shape, dtype and device of a");
    }
    return shape;
}

std::optional<std::pair<__int128, __int128>> StorageInterval(const at::Tensor& tensor)
{
    __int128 first = 0;
    const __int128 unitBytes = tensor.element_size();
    if (tensor.is_meta()) {
        const auto offset = tensor.sym_storage_offset().maybe_as_int();
        if (!offset.has_value()) {
            return std::nullopt;
        }
        first = *offset * unitBytes;
    } else {
        // The view pointer already includes its offset, even for independently wrapped DLPack storage.
        const auto data = tensor.const_data_ptr();
        TORCH_CHECK(data != nullptr, "inplace_add requires non-null data for non-empty tensors");
        first = reinterpret_cast<std::uintptr_t>(data);
    }
    __int128 last = first;
    for (int64_t dimension = 0; dimension < tensor.dim(); ++dimension) {
        const auto size = tensor.sym_size(dimension).maybe_as_int();
        const auto stride = tensor.sym_stride(dimension).maybe_as_int();
        if (!size.has_value() || !stride.has_value()) {
            return std::nullopt;
        }
        const __int128 delta = (static_cast<__int128>(*size) - 1) * *stride * unitBytes;
        if (delta < 0) {
            first += delta;
        } else {
            last += delta;
        }
    }
    return std::pair<__int128, __int128>{first, last + unitBytes};
}

bool HasDisjointStorage(const at::Tensor& inputMatrix, const at::Tensor& residualMatrix)
{
    if (inputMatrix.is_meta() &&
        inputMatrix.storage().unsafeGetStorageImpl() != residualMatrix.storage().unsafeGetStorageImpl()) {
        return true;
    }
    if (inputMatrix.sym_numel().maybe_as_int() == 0 || residualMatrix.sym_numel().maybe_as_int() == 0) {
        return true;
    }
    const auto inputInterval = StorageInterval(inputMatrix);
    const auto residualInterval = StorageInterval(residualMatrix);
    if (!inputInterval.has_value() || !residualInterval.has_value()) {
        return false;
    }
    return inputInterval->second <= residualInterval->first || residualInterval->second <= inputInterval->first;
}

bool HasSameAclView(const at::Tensor& input, const at::Tensor& residual)
{
    if (!input.defined() || !residual.defined()) {
        return false;
    }
    const auto* inputBase = input.storage().data();
    return inputBase != nullptr && inputBase == residual.storage().data() &&
           input.storage_offset() == residual.storage_offset() && input.sym_sizes().equals(residual.sym_sizes()) &&
           input.strides().equals(residual.strides());
}

at::Tensor AllocateOutput(const at::Tensor& inputMatrix, const std::optional<at::Tensor>& residualMatrix,
                          const at::Scalar& alpha, const at::Scalar& beta, bool transposeA, bool assumeSymmetricA,
                          c10::string_view fillMode)
{
    const auto shape = ValidateAndGetOutputShape(inputMatrix, residualMatrix, alpha, beta, transposeA, assumeSymmetricA,
                                                 fillMode);
    return at::empty_symint(shape, inputMatrix.options());
}

void ValidateInplaceOutput(const at::Tensor& inputMatrix, const at::Tensor& residualMatrix, const at::Scalar& alpha,
                           const at::Scalar& beta, bool transposeA, bool assumeSymmetricA, c10::string_view fillMode)
{
    ValidateAndGetOutputShape(inputMatrix, residualMatrix, alpha, beta, transposeA, assumeSymmetricA, fillMode);
    TORCH_CHECK(residualMatrix.is_contiguous(), "inplace_add requires contiguous c");
    TORCH_CHECK(!residualMatrix.is_inference() || c10::InferenceMode::is_enabled(),
                "inplace_add cannot modify an inference tensor outside inference mode");
    TORCH_CHECK(HasDisjointStorage(inputMatrix, residualMatrix),
                "inplace_add requires a and c to have disjoint storage");
    torch::autograd::check_inplace(residualMatrix, inputMatrix.requires_grad() || residualMatrix.requires_grad());
}

at::Tensor LaunchSyrk(const at::Tensor& inputMatrix, const at::Tensor& residual, at::Tensor outputMatrix,
                      const at::Scalar& alpha, const at::Scalar& beta, bool transposeA, bool assumeSymmetricA,
                      bool sameView, bool inplace)
{
    uint64_t relationTag = transposeA ? kTagOriginalTranspose : 0;
    relationTag |= sameView ? kTagSameView : 0;
    relationTag |= inplace ? kTagInplace : 0;
    relationTag |= residual.defined() ? kTagResidualPresent : 0;
    auto input = inputMatrix;
    if (!inputMatrix.is_contiguous()) {
        const auto transposed = inputMatrix.transpose(-2, -1);
        if (transposed.is_contiguous()) {
            input = transposed;
            transposeA = !transposeA;
            relationTag |= kTagCanonicalTransposeView;
        } else {
            input = inputMatrix.contiguous();
            relationTag |= kTagCanonicalInputCopy;
        }
    }
    const auto alphaValue = alpha.toFloat();
    const PanguScalarArg betaArg{beta.toFloat(), PanguScalarRole::Beta};
    auto canonicalResidual = residual;
    if (betaArg.value != 0.0f) {
        if (assumeSymmetricA && sameView) {
            canonicalResidual = input;
        } else if (canonicalResidual.defined() && !canonicalResidual.is_contiguous()) {
            canonicalResidual = canonicalResidual.contiguous();
            relationTag |= kTagResidualCanonicalCopy;
        }
    }
    relationTag |= HasSameAclView(input, canonicalResidual) ? kTagCanonicalSameView : 0;
    const PanguScalarArg alphaArg{alphaValue, PanguScalarRole::Alpha, relationTag};
    using namespace at_npu::native;
    EXEC_NPU_CMD(aclnnPanguGemmSyrk, input, canonicalResidual, alphaArg, betaArg, transposeA, "full", assumeSymmetricA,
                 outputMatrix);
    return outputMatrix;
}

at::Tensor PanguGemmSyrk(const at::Tensor& inputMatrix, const std::optional<at::Tensor>& residualMatrix,
                         const at::Scalar& alpha, const at::Scalar& beta, bool transposeA, c10::string_view fillMode,
                         bool assumeSymmetricA)
{
    auto outputMatrix = AllocateOutput(inputMatrix, residualMatrix, alpha, beta, transposeA, assumeSymmetricA,
                                       fillMode);
    const bool sameView = residualMatrix.has_value() && inputMatrix.is_set_to(*residualMatrix);
    const at::Tensor residual = residualMatrix.value_or(at::Tensor());
    return LaunchSyrk(inputMatrix, residual, outputMatrix, alpha, beta, transposeA, assumeSymmetricA, sameView, false);
}

void PanguGemmSyrkInplace(const at::Tensor& inputMatrix, const at::Tensor& residualMatrix, const at::Scalar& alpha,
                          const at::Scalar& beta, bool transposeA, c10::string_view fillMode, bool assumeSymmetricA)
{
    ValidateInplaceOutput(inputMatrix, residualMatrix, alpha, beta, transposeA, assumeSymmetricA, fillMode);
    LaunchSyrk(inputMatrix, residualMatrix, residualMatrix, alpha, beta, transposeA, assumeSymmetricA, false, true);
    torch::autograd::increment_version(residualMatrix);
}

at::Tensor PanguGemmSyrkMeta(const at::Tensor& inputMatrix, const std::optional<at::Tensor>& residualMatrix,
                             const at::Scalar& alpha, const at::Scalar& beta, bool transposeA,
                             c10::string_view fillMode, bool assumeSymmetricA)
{
    return AllocateOutput(inputMatrix, residualMatrix, alpha, beta, transposeA, assumeSymmetricA, fillMode);
}

void PanguGemmSyrkInplaceMeta(const at::Tensor& inputMatrix, const at::Tensor& residualMatrix,
                              const at::Scalar& alpha, const at::Scalar& beta, bool transposeA,
                              c10::string_view fillMode, bool assumeSymmetricA)
{
    ValidateInplaceOutput(inputMatrix, residualMatrix, alpha, beta, transposeA, assumeSymmetricA, fillMode);
}
} // namespace
} // namespace custom

TORCH_LIBRARY_IMPL(custom, PrivateUse1, operatorLibrary)
{
    operatorLibrary.impl("npu_pangu_gemm_syrk", &custom::PanguGemmSyrk);
    operatorLibrary.impl("npu_pangu_gemm_syrk_inplace_", &custom::PanguGemmSyrkInplace);
}

TORCH_LIBRARY_IMPL(custom, Meta, operatorLibrary)
{
    operatorLibrary.impl("npu_pangu_gemm_syrk", &custom::PanguGemmSyrkMeta);
    operatorLibrary.impl("npu_pangu_gemm_syrk_inplace_", &custom::PanguGemmSyrkInplaceMeta);
}

TORCH_LIBRARY_FRAGMENT(custom, operatorLibrary)
{
    operatorLibrary.def("npu_pangu_gemm_syrk(Tensor a, *, Tensor? c=None, Scalar alpha=1.0, Scalar beta=0.0, "
                        "bool transpose_a=False, str fill_mode=\"full\", bool assume_symmetric_a=False) -> Tensor");
    operatorLibrary.def("npu_pangu_gemm_syrk_inplace_(Tensor a, Tensor(a!) c, *, Scalar alpha=1.0, Scalar beta=0.0, "
                        "bool transpose_a=False, str fill_mode=\"full\", bool assume_symmetric_a=False) -> ()");
}
