# Muon Gram-NS的优化设计

## 沿短边迭代

将高矩阵转向宽矩阵处理。对每个矩阵按 `g / (norm(g) + 1e-7)` 归一化，范数使用 Frobenius 范数。每轮令 `A = X @ X.mT`，再计算 `X = a * X + (b * A + c * (A @ A)) @ X`。自适应内核根据谱估计和形状选择近似路径或回退五轮。两条路径共用一个算子，近似路径可能改变舍入和结果。

[设备内核](../../../kernels/include/xpu_kernels/muon_gram_ns/kernel.hpp) · [DeepJIT 调度](../../../csrc/ascend/muon_gram_ns.cpp) · [独立参考](../../../src/xpu_kernels/muon_gram_ns_golden.py)

## 验证范围

128×64 的 BF16 高矩阵用于检查方向。FP64 参考按五组固定系数逐轮迭代。冒烟测试不能证明病态矩阵误差上界或训练收敛。

当前接入尚无 xpu 设备验收与配对计时记录。其他工程的测量未用于本库的性能表。
