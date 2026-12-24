# 算子文档

点击算子名查看接口与使用方法，点击功能了解优化设计、完整测量和适用范围。

| 算子 | 功能与方案 | 典型输入 | 设备与计时 | 耗时 (μs) | 加速比 / 状态 |
| --- | --- | --- | --- | --- | --- |
| [`rms_norm`](rms_norm/README.md) | [RMS 归一化 · `optimized` · 对照 CANN](rms_norm/optimization.md) | 2048×20480 | 950DT · BF16 · Kernel | 82.89 → 51.27 | 1.62× |
| [`mhc_post_backward`](mhc_post_backward/README.md) | [mHC 四路梯度 · `optimized` · 对照 CANN](mhc_post_backward/optimization.md) | 2048×4×6144 | 950DT · BF16 · Kernel | 295.69 → 89.44 | 3.31× |
| [`gemm_syrk`](gemm_syrk/README.md) | [对称自乘与残差融合 · `optimized` · 对照 Matmul](gemm_syrk/optimization.md) | 5×4608×7168 | 950DT · BF16 · Kernel | 3556.11 → 1918.30 | 1.85× |
| [`fused_quant_payload`](fused_quant_payload/README.md) | [量化与通信打包 · `optimized` · 对照 PyTorch](fused_quant_payload/optimization.md) | 16×2560 | 950DT · BF16 · Kernel | 53.19 → 3.70 | 14.39× |
| [`fused_send_slots`](fused_send_slots/README.md) | [专家结果槽位整理 · `optimized` · 对照 PyTorch](fused_send_slots/optimization.md) | 256×2560 | 950DT · BF16 · Kernel | 22.52 → 3.46 | 6.51× |
| [`fused_owner_combine`](fused_owner_combine/README.md) | [专家输出加权合并 · `optimized` · 对照 PyTorch](fused_owner_combine/optimization.md) | 2×16×8×2560 | 950DT · BF16 · Kernel | 32.59 → 3.54 | 9.21× |
| [`muon_gram_ns`](muon_gram_ns/README.md) | [Muon 五轮正交化 · `optimized` · 对照 PyTorch](muon_gram_ns/optimization.md) | 2304×7168 | 950DT · BF16 · Kernel | 2814.36 → 1415.37 | 1.99× |
| [`engram_mhc`](engram_mhc/README.md) | [Engram 四路残差融合 · `optimized` · 对照 PyTorch](engram_mhc/optimization.md) | 4096×4×3584 | 950DT · BF16 · Kernel | 4823.06 → 1515.00 | 3.18× |
| [`engram_mhc_backward`](engram_mhc_backward/README.md) | [Engram 四路残差反向 · `optimized` · 对照 PyTorch](engram_mhc_backward/optimization.md) | 1024×4×3584 | 950DT · BF16 · Kernel | 2965.11 → 653.44 | 4.54× |
| [`grouped_matmul_activation_quant`](grouped_matmul_activation_quant/README.md) | [分组矩阵乘、GeLU 与 MX 量化 · `optimized` · 对照 PyTorch](grouped_matmul_activation_quant/optimization.md) | 4096×3584 | 950DT · float8_e4m3fn · Kernel | 692.28 → 140.60 | 4.92× |
