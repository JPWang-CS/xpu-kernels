# 算子文档

点击算子名查看接口与使用方法，点击功能了解优化设计、完整测量和适用范围。

| 算子 | 功能与方案 | 典型输入 | 设备与计时 | 耗时 (μs) | 加速比 / 状态 |
| --- | --- | --- | --- | --- | --- |
| [`rms_norm`](rms_norm/README.md) | [RMS 归一化 · `optimized`](rms_norm/optimization.md) | 2048×20480 | 950DT · BF16 · Event | 83.16 → 48.53 | 1.71× |
| [`mhc_post_backward`](mhc_post_backward/README.md) | [mHC 四路梯度 · `optimized`](mhc_post_backward/optimization.md) | 2048×4×6144 | 950DT · BF16 · Kernel | 295.69 → 89.44 | 3.31× |
| [`fused_quant_payload`](fused_quant_payload/README.md) | [量化与通信打包](fused_quant_payload/optimization.md) | 16×2560 | NPU · BF16 | — | 待设备验证 |
| [`fused_send_slots`](fused_send_slots/README.md) | [专家结果槽位整理](fused_send_slots/optimization.md) | N×2560 | NPU · BF16 | — | 待设备验证 |
| [`fused_owner_combine`](fused_owner_combine/README.md) | [专家输出加权合并](fused_owner_combine/optimization.md) | 2×16×8×2560 | NPU · BF16 | — | 待设备验证 |
| [`gemm_syrk`](gemm_syrk/README.md) | [对称自乘与残差融合](gemm_syrk/optimization.md) | 513×512 | 950DT · BF16 · Event | 21.07 | 固定用例通过 |
| [`muon_gram_ns`](muon_gram_ns/README.md) | [Muon 五轮正交化](muon_gram_ns/optimization.md) | 128×64 | 950DT · BF16 · Event | 55.80 | 固定用例通过 |
| [`engram_mhc`](engram_mhc/README.md) | [Engram 四路残差融合](engram_mhc/optimization.md) | 1024×4×3584 | 950DT · BF16 · Event | 406.25 | 固定用例通过 |
| [`engram_mhc_backward`](engram_mhc_backward/README.md) | [Engram 四路残差反向](engram_mhc_backward/optimization.md) | 256×4×256 | 950DT · BF16 · Event | 62.89 | 固定用例通过 |
| [`grouped_matmul_activation_quant`](grouped_matmul_activation_quant/README.md) | [分组矩阵乘、GeLU 与 MX 量化](grouped_matmul_activation_quant/optimization.md) | 256×256 | 950DT · MXFP8 · Event | 68.03 | 固定用例通过 |
