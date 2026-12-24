#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include "resident_launch.h"

// Physical layout [batch, long dimension, short dimension].
std::vector<torch::Tensor> muon_gram_ns(std::vector<torch::Tensor> inputs,
                                       std::vector<torch::Tensor> outputs) {
    TORCH_CHECK(inputs.size() == 1 && outputs.size() == 1, "expected one input and output");
    const auto& g = inputs[0];
    const auto& y = outputs[0];
    TORCH_CHECK(g.device().type() == c10::DeviceType::PrivateUse1 && g.dim() == 3 &&
                g.is_contiguous() && g.scalar_type() == at::kBFloat16 &&
                y.device() == g.device() && y.sizes() == g.sizes() && y.is_contiguous() &&
                y.scalar_type() == g.scalar_type(), "expected contiguous BF16 NPU tensors");
    TORCH_CHECK(g.size(0) > 0 && g.size(0) <= 65535 && g.size(2) > 0 &&
                g.size(2) <= g.size(1) && g.size(1) <= 65408 &&
                g.size(1) % 64 == 0 && g.size(2) % 64 == 0, "invalid physical Gram-NS shape");
    c10::DeviceGuard guard(g.device());
    static auto jit = [] {
        const char* value = std::getenv("XPU_KERNELS_ROOT");
        TORCH_CHECK(value, "missing XPU_KERNELS_ROOT");
        const auto root = std::filesystem::absolute(value).lexically_normal();
        return deep_jit::create_lazy_jit<deep_jit::Ascend>(deep_jit::Config(
            root, "XPU_KERNELS", "muon-gram-ns", {root / "kernels" / "include"}, {"xpu_kernels/"}));
    }();
    auto& rt = *jit.get();
    TORCH_CHECK(rt.device.get_npu_arch() == 3510, "Muon requires Ascend 950");
    const int cores = std::min({32, rt.device.get_num_cube_cores(), rt.device.get_num_vec_cores()/2});
    TORCH_CHECK(cores > 0, "no available Cube/Vector pairs");
    const int64_t m = (g.size(2) + 127) / 128 * 128;
    const int64_t k = (g.size(1) + 127) / 128 * 128;
    const int64_t coeff = (m == g.size(2) && k == g.size(1)) ? 6 : 10;
    auto scratch = torch::empty({16*m*m + coeff*m*k + 131072}, g.options().dtype(at::kByte));
    auto kernel = rt.compile("xpu_muon_gram_ns", "#include <xpu_kernels/muon_gram_ns/kernel.hpp>\n");
    launch_resident(kernel, cores, g.data_ptr(), y.data_ptr(), scratch.data_ptr(),
                    int32_t(g.size(0)), int32_t(g.size(2)), int32_t(g.size(1)), int32_t(cores));
    return outputs;
}
