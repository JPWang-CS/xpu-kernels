# 分组计算与量化

[主机端](../../../csrc/ascend/grouped_matmul_activation_quant.cpp) 按 L1 和 UB 容量选择矩阵分块。[设备端](../../../kernels/include/xpu_kernels/grouped_matmul_activation_quant/kernel.hpp) 使用分组调度，Cube 计算 MXFP8 矩阵乘，Vector 执行 GeLU 和动态量化。仅提供非转置权重、scale_alg=0 这一条接口。

[独立参考](../../../src/xpu_kernels/grouped_matmul_activation_quant_golden.py) 将 NZ 还原为稠密矩阵，展开输入指数并用 FP64 逐专家计算，在量化前舍入到 BF16。固定用例覆盖两个专家、分组边界和零块。设备编译、随机输入精度和耗时尚未验证。
