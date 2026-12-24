#pragma once
#include <xpu_kernels/muon_gram_ns/arch35__muon_kernel.hpp>

extern "C" __global__ __aicore__ void xpu_muon_gram_ns(
    GM_ADDR input, GM_ADDR output, GM_ADDR workspace,
    int32_t batch, int32_t shortDim, int32_t longDim, int32_t cores) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunMuon(input, output, workspace, batch, shortDim, longDim, cores);
}
