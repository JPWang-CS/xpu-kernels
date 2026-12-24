# Omni training sources for Ascend 950

These are operator-specific source files from [Omni Ops](https://gitee.com/yiqiao-wjp/omni-ops), retained under the [CANN Open Software License 2.0](LICENSE) for Huawei AI systems only. Upstream paths and copyright notices are preserved.

| Operator | Source branch |
| --- | --- |
| pangu_gemm_syrk | codex/pangu-gemm-syrk |
| pangu_muon_gram_ns | codex/muon-gram-ns |
| pangu_engram_mhc | codex/pangu-engram-mhc-forward |
| pangu_engram_mhc_backward | codex/pangu-engram-mhc-backward |

Each subtree contains the operator CMake files, ACLNN API, host tiling, device kernel and PyTorch adapter. These are components of the upstream training build. They depend on its common headers, build system and registrations. In particular, Muon requires the shared schema `npu_pangu_muon_gram_ns(Tensor g) -> Tensor` in the upstream custom namespace.

The xpu Python package calls the installed extension. It does not compile these files on import. See [runtime requirements](../../docs/getting-started.md#omni-training).
