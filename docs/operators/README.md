# 算子文档

点击算子名查看接口与使用方法，点击功能了解优化设计、完整测量和适用范围。

| 算子 | 功能与方案 | 典型输入 | 设备与计时 | 原生 → 最优 (μs) | 加速比 / 状态 |
| --- | --- | --- | --- | --- | --- |
| [`rms_norm`](rms_norm/README.md) | [RMS 归一化 · `optimized`](rms_norm/optimization.md) | 2048×20480 | 950DT · BF16 · Event | 83.16 → 48.53 | 1.71× |
| [`mhc_post_backward`](mhc_post_backward/README.md) | [mHC 四路梯度 · `optimized`](mhc_post_backward/optimization.md) | 2048×4×6144 | 950DT · BF16 · Kernel | 295.69 → 89.44 | 3.31× |
| [`fused_quant_payload`](fused_quant_payload/README.md) | [量化与通信打包](fused_quant_payload/optimization.md) | 16×2560 | NPU · BF16 | — | 待设备验证 |
| [`fused_send_slots`](fused_send_slots/README.md) | [专家结果槽位整理](fused_send_slots/optimization.md) | N×2560 | NPU · BF16 | — | 待设备验证 |
| [`fused_owner_combine`](fused_owner_combine/README.md) | [专家输出加权合并](fused_owner_combine/optimization.md) | 2×16×8×2560 | NPU · BF16 | — | 待设备验证 |
