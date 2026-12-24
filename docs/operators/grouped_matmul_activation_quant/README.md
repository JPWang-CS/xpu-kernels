# 分组矩阵乘、GeLU 与 MXFP8 量化

`y, y_scale = grouped_matmul_activation_quant(x, group_list, weight, weight_scale, x_scale)`

每个专家处理一段连续的 token。矩阵乘之后执行 tanh 近似 GeLU，再按行内每 32 个通道共享一个指数。目标设备为 Ascend 950。

| 参数 | 物理形状 | 类型 |
| --- | --- | --- |
| x | M × K | E4M3FN |
| group_list | E | INT64 累计行尾，末项为 M |
| weight | E × (N/32) × (K/16) × 16 × 32 | E4M3FN，NZ |
| weight_scale | E × (K/64) × N × 2 | E8M0 原始字节 |
| x_scale | M × (K/64) × 2 | E8M0 原始字节 |
| y | M × N | E4M3FN |
| y_scale | M × (N/64) × 2 | E8M0 原始字节 |

K、N 为 256 的正整数倍，专家数为 1 到 1024。允许空专家。入口读取累计行尾做边界检查，会触发设备同步。

```bash
python -m xpu_kernels.cli test --device npu --operator grouped_matmul_activation_quant
python -m xpu_kernels.cli bench --device npu --operator grouped_matmul_activation_quant --warmup 20 --batches 10 --iterations-per-batch 50
```

[实现与验证范围](optimization.md)
