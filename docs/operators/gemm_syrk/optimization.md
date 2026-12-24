# GEMM SYRK的优化设计

## 上三角任务

普通矩阵乘会分别计算两个对称块。内核按上三角块分配工作，在写回时生成另一半。非对称残差的两个位置必须分别读取 `c[i,j]` 和 `c[j,i]`。调度会根据尾块、归约长度和可用核心数选择分块。

[设备内核](../../../kernels/include/xpu_kernels/gemm_syrk/kernel.hpp) · [DeepJIT 调度](../../../csrc/ascend/gemm_syrk.cpp) · [独立参考](../../../src/xpu_kernels/gemm_syrk_golden.py)

## 验证范围

513×512 的 BF16 输入覆盖非对齐尾块。独立参考按 FP64 计算完整矩阵。

当前接入尚无 xpu 设备验收与配对计时记录。其他工程的测量未用于本库的性能表。
