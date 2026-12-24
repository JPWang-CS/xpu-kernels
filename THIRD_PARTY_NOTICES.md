# Third-party notices

## DeepJIT

`third-party/deep-jit` is an upstream Git submodule. Its license and notices remain in that directory. The project uses DeepJIT for Ascend runtime compilation, loading and launch.

## Ascend mHC post backward

The NPU implementation under `kernels/include/xpu_kernels/mhc_post_backward/` derives from the `AiInfraMhcPostBackward` implementation in omni-ops, at `training/ascendc/src/ops-transformer/mhc/ai_infra_mhc_post_backward/op_kernel/arch35/`.

Copyright (c) 2026 Huawei Technologies Co., Ltd. These files retain the **CANN Open Software License Agreement Version 2.0**, included at [kernels/include/xpu_kernels/mhc_post_backward/LICENSE](kernels/include/xpu_kernels/mhc_post_backward/LICENSE). These NPU-specific components are distributed under that CANN license.

The original Cube computation and fused Vector implementation are retained. Integration changes use canonical includes for DeepJIT, retain the optimized tiling record, and add `mhc_post_backward_ascend.hpp` as a JIT entry. The latter is distributed under the same CANN license. The host adapter calculates shape/device-dependent launch metadata and uses the current NPU stream. DeepJIT compiles and loads this path from the project cache.

The public Python API, independent FP64 equations, CLI and tests are project code. Supported shapes and validation results are documented in [the operator guide](docs/operators/mhc_post_backward/README.md).

## Ascend C RMSNorm row-retain implementation

`kernels/include/xpu_kernels/rms_norm/` contains the exact-scope Ascend C
optimization implementation and its shared CANN reduction dependencies. The
CANN native baseline remains `torch_npu.npu_rms_norm`; the public upstream
operator reference is [CANN ops-nn/norm/rms_norm](https://gitcode.com/cann/ops-nn/tree/master/norm/rms_norm).
The optimized implementation is selected by `XPU_RMS_ROW_SLOTS` through
`kernels/include/xpu_kernels/rms_norm/kernel.hpp` and exports the common
DeepJIT symbol `rms_norm`.

The copied Ascend C files retain the **CANN Open Software License Agreement
Version 2.0**. The complete license text is included at
[kernels/include/xpu_kernels/rms_norm/LICENSE](kernels/include/xpu_kernels/rms_norm/LICENSE).
The installed CANN toolkit provides the external Ascend C system headers and OPP dependencies.

## DeepSeek TileKernels GPU mHC post backward

`src/xpu_kernels/backends/_tilekernels/post_cuda.py` is the upstream GPU implementation from [deepseek-ai/TileKernels](https://github.com/deepseek-ai/TileKernels/blob/main/tile_kernels/mhc/post_cuda.py). It is retained under the MIT License, copyright 2026 DeepSeek, included alongside the file. The xpu-kernels adapter flattens token axes, reorders inputs/outputs, and selects the upstream thread/block parameters. The kernel computation is unchanged and uses TileLang to generate CUDA code.


## Fixed-capacity MoE Ascend C kernels

`fused_quant_payload`, `fused_send_slots`, and `fused_owner_combine` retain
the Ascend C computation from the fixed-capacity two-rank MoE experiment.
These custom MoE device files and their integration are project code,
distributed under the repository Apache-2.0 license included in each kernel directory. Integration replaces OPP tiling-pointer
plumbing with DeepJIT scalar arguments. The package contains the kernel and
integration sources; the installed CANN toolkit supplies SDK headers.
Python APIs, independent references, tests and the composition example are
project code. The composition takes an existing process group and expert
callback supplied by the caller. Model integration and environment setup are
configured by the application.

## Ascend 950 training and quantization kernels

The following kernels and host tiling code are adapted from
[Omni Ops](https://gitee.com/yiqiao-wjp/omni-ops) for direct compilation with DeepJIT.

| Operator | Source branch |
| --- | --- |
| pangu_gemm_syrk | codex/pangu-gemm-syrk |
| pangu_muon_gram_ns | codex/muon-gram-ns |
| pangu_engram_mhc | codex/pangu-engram-mhc-forward |
| pangu_engram_mhc_backward | codex/pangu-engram-mhc-backward |

Grouped Matmul Activation Quant adapts the Ascend ops-transformer GMM and
ops-tensor Blaze headers. These derivatives retain their copyright notices
and CANN Open Software License 2.0 for Huawei AI systems only. Each operator
includes a LICENSE under its own kernels/include/xpu_kernels directory.
