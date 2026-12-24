# Engram mHC 反向的优化设计

## 复用训练缓存

先对门控增量的 RMSNorm 求导，再计算投影、门控和两路归一化梯度。将残差旁路的上游梯度加回，按需执行 4H RMSNorm 反向，最后计算 mHC Post 的四项梯度。共享 Value 的梯度需要汇总四路贡献。

[设备内核](../../../kernels/include/xpu_kernels/engram_mhc_backward/kernel.hpp) · [DeepJIT 调度](../../../csrc/ascend/engram_mhc_backward.cpp) · [独立参考](../../../src/xpu_kernels/engram_mhc_backward_golden.py)

## 验证范围

使用 `T=H=K=256` 的 BF16 输入和对应缓存。CPU 参考重新计算 FP64 前向并用自动微分求导，另以中心差分核对残差梯度。

当前接入尚无 xpu 设备验收与配对计时记录。其他工程的测量未用于本库的性能表。
