# 设备内核实测

Ascend 950DT 使用 msprof，NVIDIA L20X 使用 Nsight Compute。表中耗时单位为 μs。加速比仅比较同一台 950DT 上的基线与 XPU 实现。小于 1 表示当前实现更慢。

[采集与校验](../benchmarking.md#同卡配对测量) · [算子索引](../operators/README.md)

## [RMSNorm](../operators/rms_norm/optimization.md) · BF16

[950DT 样本](../../results/benchmarks/rms_norm-msprof.jsonl)

| 输入 | 950DT CANN | 950DT XPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 2048×20480 | 82.89 | 51.27 | 1.62× |
| 4096×20480 | 202.72 | 106.31 | 1.91× |

## [mHC Post Backward](../operators/mhc_post_backward/optimization.md) · BF16

[950DT 样本](../../results/benchmarks/mhc-post-backward-msprof.jsonl) · [L20X 样本](../../results/benchmarks/mhc-post-backward-gpu-ncu.jsonl)

| 输入 | 950DT CANN | 950DT XPU | 加速比 | L20X TileLang |
| :--- | ---: | ---: | ---: | ---: |
| 2048×4×2560 | 125.43 | 43.17 | 2.91× | 41.12 |
| 2048×4×5120 | 205.60 | 75.94 | 2.71× | 78.82 |
| 2048×4×6144 | 295.69 | 89.44 | 3.31× | 93.06 |
| 2048×4×7168 | 329.05 | 120.86 | 2.72× | 104.86 |
| 8192×4×2560 | 502.19 | 187.78 | 2.67× | 143.14 |
| 8192×4×5120 | 815.81 | 367.35 | 2.22× | 281.25 |
| 8192×4×6144 | 1174.60 | 439.07 | 2.68× | 337.22 |
| 8192×4×7168 | 1304.92 | 522.72 | 2.50× | 394.59 |
| 32768×4×2560 | 2000.42 | 738.55 | 2.71× | 550.82 |
| 32768×4×5120 | 3242.82 | 1455.09 | 2.23× | 1106.24 |
| 32768×4×6144 | 4678.83 | 1736.37 | 2.69× | 1330.08 |
| 32768×4×7168 | 5199.66 | 2076.41 | 2.50× | 1558.30 |
| 2×1024×4×6144 | 295.39 | 89.94 | 3.28× | 89.89 |
| 3×1024×4×6144 | 445.60 | 172.50 | 2.58× | 132.26 |
| 2×4096×4×6144 | 1174.74 | 442.26 | 2.66× | 336.54 |
| 3×8192×4×6144 | 3513.41 | 1337.93 | 2.63× | 998.72 |

## [GEMM SYRK](../operators/gemm_syrk/optimization.md) · BF16

[950DT 样本](../../results/benchmarks/gemm_syrk-model.jsonl)

| 输入 | 950DT Matmul | 950DT XPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 5×2304×7168 | 979.83 | 522.83 | 1.87× |
| 5×4608×7168 | 3556.11 | 1918.30 | 1.85× |
| 5×4608×4608 | 2289.72 | 1246.50 | 1.84× |
| 1×6144×7168 | 1259.10 | 672.47 | 1.87× |
| 1×7168×7168 | 1713.65 | 911.70 | 1.88× |
| 1×7168×32256 | 7676.85 | 4064.33 | 1.89× |
| 5×1792×3584 | 287.77 | 161.45 | 1.78× |
| 5×3584×3584 | 1117.01 | 605.56 | 1.84× |
| 1×3584×3840 | 237.34 | 138.02 | 1.72× |
| 1×3584×3584 | 221.86 | 129.02 | 1.72× |
| 1×3584×32256 | 1925.07 | 1109.38 | 1.74× |

## [Quant Payload](../operators/fused_quant_payload/optimization.md) · BF16

[950DT 样本](../../results/benchmarks/fused_quant_payload-paired.jsonl)

| 输入 | 950DT PyTorch | 950DT XPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 16×2560 | 53.19 | 3.70 | 14.39× |

## [Send Slots](../operators/fused_send_slots/optimization.md) · BF16

[950DT 样本](../../results/benchmarks/fused_send_slots-paired.jsonl)

| 输入 | 950DT PyTorch | 950DT XPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 256×2560 | 22.52 | 3.46 | 6.51× |

## [Owner Combine](../operators/fused_owner_combine/optimization.md) · BF16

[950DT 样本](../../results/benchmarks/fused_owner_combine-paired.jsonl)

| 输入 | 950DT PyTorch | 950DT XPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 2×16×8×2560 | 32.59 | 3.54 | 9.21× |

## [Muon Gram-NS](../operators/muon_gram_ns/optimization.md) · BF16

[950DT 样本](../../results/benchmarks/muon_gram_ns-model.jsonl)

| 输入 | 950DT PyTorch | 950DT XPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 1792×3584 | 1029.70 | 535.48 | 1.92× |
| 2304×7168 | 2814.36 | 1415.37 | 1.99× |
| 3584×3584 | 3878.16 | 1940.63 | 2.00× |

## [Engram mHC](../operators/engram_mhc/optimization.md) · BF16

[950DT 样本](../../results/benchmarks/engram_mhc-paired.jsonl)

| 输入 | 950DT PyTorch | 950DT XPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 1024×4×3584 · K=3840 | 1073.84 | 406.95 | 2.64× |
| 2048×4×3584 · K=3840 | 2397.26 | 847.95 | 2.83× |
| 4096×4×3584 · K=3840 | 4823.06 | 1515.00 | 3.18× |

## [Engram mHC Backward](../operators/engram_mhc_backward/optimization.md) · BF16

[950DT 样本](../../results/benchmarks/engram_mhc_backward-model.jsonl)

| 输入 | 950DT PyTorch | 950DT XPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 1024×4×3584 · K=3840 | 2965.11 | 653.44 | 4.54× |

## [Grouped MM + GeLU + MXFP8](../operators/grouped_matmul_activation_quant/optimization.md) · MXFP8

[950DT 样本](../../results/benchmarks/grouped_matmul_activation_quant-model.jsonl)

| 输入 | 950DT PyTorch | 950DT XPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 4096×3584 · N=3584 · E=2 | 692.28 | 140.60 | 4.92× |
| 4096×7168 · N=4608 · E=2 | 1483.80 | 369.64 | 4.01× |
