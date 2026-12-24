# Benchmark records

Each `xpu-kernels bench` run writes one JSONL file here. Keep the raw records with the hardware name, device index, shape, dtype, software versions, Event timing method, warmup/batch parameters, per-batch samples, and matching historical best. Golden is recorded as a correctness reference only. Native PyTorch/torch_npu RMSNorm is optional (`--native-reference`).

Schema 3 identifies `operator` and `implementation`, and records correctness status, maximum absolute error and tolerances. GPU implementations are `cuda`, `triton` and `torch` (GPU primitive composition); NPU uses `ascendc`. Historical best matches operator, implementation, device, hardware, shape, dtype, software and timing settings. Legacy schema 2 GPU records represent Triton; NPU records represent Ascend C.

The v2 files contain 48 shapes and three dtypes: 432 GPU rows and 144 NPU rows. All 576 rows passed the independent golden check. The [performance table](../../docs/performance/README.md) is generated directly from these files. The v1 records remain unchanged.

Only sanitized, compact JSONL and this schema note are intended for Git. Profiler traces, compiler output, and temporary build files remain ignored.

## CANN mainline comparisons

`rmsnorm-npu-mainline.jsonl`: 48 shapes x 3 dtypes x 2 implementations, 288 records. Schema4 records each implementation independently, including output allocation policy. NPU native and Ascend C both allocate outputs per call. Each uses its own documented numerical reference because Pangu and CANN RMSNorm differ in intermediate casting. Historical comparisons must match output allocation and timing settings as well as software/device identity.

`mhc-post-backward-npu-mainline.jsonl`: 16 BF16 TND/BSND shapes, CANN mainline native and final optimized, 32 Event records. Both allocate four outputs per call. Correctness samples boundary/interior tokens with independent CPU FP64 equations; representative full-output tests also run on the device.

`mhc-post-backward-msprof.jsonl`: the same 16 shapes and two implementations, official msprof MIX_AIC Task Duration(us). Each row retains five post-warmup samples and links a compact public CSV preserving all25 launches, Task IDs, stream, shape and source row. Public performance tables use these kernel medians.

The historical `mhc-post-backward-history.jsonl` and `mhc-post-backward-a1b-paired.jsonl` describe earlier private implementations; their predecessor columns record those earlier routes. The CANN mainline baseline is recorded in the mainline files below. The initial migration Event file is retained as a separate installation/run record.

## GPU mainline records

`rmsnorm-gpu-mainline.jsonl`: BF16, 48 shapes and four implementations (`cuda`, `triton`, `torch` composition, and PyTorch `native`), 192 schema 4 records. Run with `--native-reference`; all four implementations allocate their output per call, matching the NPU native comparison policy. The GPU composition also creates its intermediate tensors per call. All implementation correctness checks passed.

`mhc-post-backward-gpu-tilelang.jsonl`: BF16, the same 16 shape/dtype/distribution cases as the NPU matrix, one TileLang implementation and 16 Event records. Each device creates its own input tensors. Each record includes six-token FP64 golden samples, output allocation per call, 20 warmups, 10 batches and 50 calls per batch; all correctness checks passed.

`mhc-post-backward-gpu-ncu.jsonl`: 16 per-shape NCU summaries for `mhc_post_bwd_cuda_kernel`, using kernel replay and `gpu__time_duration.sum`; each summary contains five measured samples after 20 warmups. [mhc-gpu-tilelang.csv](../../docs/performance/data/mhc-gpu-tilelang.csv) preserves all 400 warmup and measured launches across the 16 shapes. The NCU correctness samples and matching Event results passed.

The absolute-latency figures are [RMSNorm](../../docs/assets/benchmark-rmsnorm.png) and [mHC Post Backward](../../docs/assets/benchmark-mhc.png). Their independent panels compare matching shape, dtype and input distribution on each device; each device generates its own random inputs. The [historical RMSNorm tables](../../docs/performance/README.md) and [mHC measurements](../../docs/operators/mhc_post_backward/optimization.md) contain the full cross-device matrices. Historical benchmark JSONL files above remain unchanged.

## Historical MoE deployment intervals

`moe-fixed-capacity-historical.jsonl` contains five archived comparisons from a
two-card Ascend 910B3 Pangu 92B deployment with INT8 expert weights and BF16 hidden states. These records use
`record_kind=historical_model_device_interval`, separate from the operator
benchmark schemas above. Each arm has one formal window. The durations are
whole-model device business intervals from official msprof task-time data,
taking the slower rank; the original decimal microseconds are retained.

The candidate combines fixed-capacity communication, three fused kernels, a
dedicated expert-parallel group and graph adaptation. The timing object is the
whole-model device business interval; individual-kernel and migrated DeepJIT
measurements use their own records. Per-case output evidence is retained, and
`suite_precision=UNRESOLVED_S7_TOKEN_MISMATCH` records the unresolved
long-output failure. These rows remain outside the operator historical-best
matcher; `precision_21=NOT_RUN` records the current acceptance state.
The homepage converts selected durations to seconds with the shared renderer.


## DeepJIT 固定输入

文件名为 `<api>-npu.jsonl`，记录类型为 `deepjit_operator_smoke_bench`。每条记录包括输入形状、运行环境、非默认流逐输出误差和 10 批 Event 单次耗时。这些记录仅用于历史调用开销分析。缺少原生对照时不计算加速比。具体输入和验证边界见[各算子说明](../../docs/operators/README.md)。

## Ascend 950DT 内核实测

原始单算子记录保存在 `*-msprof.jsonl`。九项记录包含固定输入的参考误差、内核名、CSV 行号和 20 次测量。Muon 的非方阵用时包括必要的布局变换。mHC Post Backward 沿用已有的 16 组 NPU 与 GPU 记录。详见[采集方法](../../docs/benchmarking.md#ascend-内核采集矩阵)。

## 同卡对照

首页按 [算子清单](../../tools/operator_catalog.json) 选择记录。RMSNorm 与 mHC Post Backward 对照 CANN。其它算子使用 `*-paired.jsonl` 或 `*-model.jsonl`，同一进程内先测基线再测本库。实际执行的 CANN 原生算子和单算子拼接分别标注。每条记录含设备任务序列、各调用分隔符的 CSV 行号、逐次耗时、误差与环境。训练算子的小尺寸与尾块用例仅保留在回归记录中。详见[模型尺寸与方法](../../docs/benchmarking.md#模型尺寸)。

分组量化的 `grouped_matmul_activation_quant-model.jsonl` 包含 CANN 原生与本库的同卡记录。`grouped_matmul_activation_quant-paired.jsonl` 是此前的 BF16 展开拼接实验，仅保留用于回归，不用于当前性能展示。
