#pragma once
#include <array>
#include <cstring>
#include <type_traits>
#include <deep_jit/backend/ascend/backend.hpp>

// DeepJIT exposes the compiled handle and the ABI alignment rule, but its
// LaunchOptions currently lacks the all-resident attribute required by SyncAll.
template <class... Args>
void launch_resident(const std::shared_ptr<deep_jit::ascend::Kernel>& kernel,
                     uint32_t blocks, const Args&... args) {
    static_assert((std::is_trivially_copyable_v<Args> && ...));
    constexpr size_t size = [] {
        size_t n = 0;
        ((n = deep_jit::ascend::align_kernel_arg<Args>(n) + sizeof(Args)), ...);
        return (n + 7) & ~size_t(7);
    }();
    alignas(8) std::array<unsigned char, size> buffer{};
    size_t offset = 0;
    ((offset = deep_jit::ascend::align_kernel_arg<Args>(offset),
      std::memcpy(buffer.data() + offset, &args, sizeof(Args)), offset += sizeof(Args)), ...);
    aclrtLaunchKernelAttr attrs[2]{};
    attrs[0].id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
    attrs[0].value.schemMode = 1;
    attrs[1].id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    attrs[1].value.timeout = 30;
    aclrtLaunchKernelCfg cfg{};
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    aclrtStream stream = c10_npu::getCurrentNPUStream();
    DJ_ACL_CHECK(deep_jit::ascend::driver::lazy_aclrtLaunchKernelWithHostArgs(
        kernel->kernel_handle, blocks, stream, &cfg, buffer.data(), size, nullptr, 0));
}
