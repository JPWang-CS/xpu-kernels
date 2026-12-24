# Engram mHC 前向的优化设计

## 四路共享 Value

先计算 `mixed = h_res.mT @ residual_in + h_post[..., None] * h_out[..., None, :]`。传入 `block_post_gamma` 时沿 4H 归一化。四路分别投影 Key，共享一份 Value。归一化后的 Key 与 Query 做内积并除以 `sqrt(H)`，再经过带符号平方根与 sigmoid 得到门值。用门值缩放 Value，沿 H 归一化后加回残差。RMSNorm 使用 `epsilon=1e-6`。

[设备内核](../../../kernels/include/xpu_kernels/engram_mhc/kernel.hpp) · [DeepJIT 调度](../../../csrc/ascend/engram_mhc.cpp) · [独立参考](../../../src/xpu_kernels/engram_mhc_golden.py)

## 验证范围

使用 1024 个相同 token 和只有第一列非零的 memory，FP64 参考可缩减到一行、一个有效列。此例不覆盖 FP8 精度。

当前接入尚无 xpu 设备验收与配对计时记录。其他工程的测量未用于本库的性能表。
