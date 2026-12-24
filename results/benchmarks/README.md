# 基准记录索引

[内核实测](../../docs/performance/kernel-matrix.md) · [同卡配对](#同卡配对对照) · [历史实验](../../docs/performance/README.md) · [采集方法](../../docs/benchmarking.md)

每次运行 `xpu-kernels bench` 会在本目录写入一个 JSONL 文件，保留设备型号、卡号、形状、数据类型、软件版本、计时方式、预热与批次参数、逐批样本以及同条件历史最优。独立参考实现用于检查输出。原生 PyTorch 或 `torch_npu` RMSNorm 通过 `--native-reference` 启用。

Git 仅跟踪脱敏后的精简 JSONL 与本索引，profiler 原始轨迹、编译输出和临时构建文件保留在忽略目录中。

## 历史 RMSNorm Event 记录（Schema 2 与 Schema 3）

Schema 3 标明 `operator` 与 `implementation`，并记录正确性状态、最大绝对误差和容差。GPU 实现为 `cuda`、`triton`、`torch`（GPU 单算子拼接），NPU 实现为 `ascendc`。历史最优按算子、实现、设备、硬件型号、形状、数据类型、软件版本与计时条件匹配。早期 Schema 2 记录中 GPU 对应 Triton，NPU 对应 Ascend C。

v2 文件覆盖 48 个形状与 3 种精度，含 432 条 GPU 记录（`rmsnorm-gpu-v2.jsonl`）和 144 条 NPU 记录（`rmsnorm-npu-v2.jsonl`），共 576 项全部通过独立 golden 校验。[预分配输出性能表](../../docs/performance/rmsnorm-preallocated.md) 由这两份文件生成，v1 记录（`rmsnorm-gpu-v1.jsonl`、`rmsnorm-npu-v1.jsonl`）原样保留。

## CANN 主线对照记录

- `rmsnorm-npu-mainline.jsonl` 包含 48 个形状 × 3 种精度 × 2 种实现共 288 条 Schema 4 记录，按实现独立记录输出分配策略。NPU 原生与旧版 Ascend C 均逐调用分配输出，由于盘古与 CANN 的中间精度转换顺序不同，各自使用对应数值参考。
- `mhc-post-backward-npu-mainline.jsonl` 包含 16 个 BF16 TND/BSND 形状，覆盖 CANN 主线原生与最终优化实现共 32 条 Event 记录。两端每次调用分配四个输出，用独立 CPU FP64 公式抽检边界与内部 token，代表形状另做全量输出设备测试。
- `mhc-post-backward-msprof.jsonl` 覆盖相同 16 个形状和两种实现，记录官方 msprof `MIX_AIC` 的 `Task Duration(us)`。每行保留预热后的 5 次样本，并关联公开 CSV（保留全部 25 次 launch、Task ID、stream、形状与源行号），公开性能表采用其中的内核耗时中位数。
- 历史文件 `mhc-post-backward-history.jsonl`、`mhc-post-backward-a1b-paired.jsonl` 以及早期迁移 Event 文件保留了私有前代实现与初始安装记录，不作为当前 CANN 主线基线。

## GPU 主线与 NCU 记录

- `rmsnorm-gpu-mainline.jsonl` 包含 BF16 下 48 个形状 × 4 种实现（`cuda`、`triton`、`torch` 单算子拼接、PyTorch `native`）共 192 条 Schema 4 记录。采集时开启 `--native-reference`，四种实现均逐调用分配输出（拼接路径同步创建中间张量），全部通过正确性检查。
- `mhc-post-backward-gpu-tilelang.jsonl` 覆盖与 NPU 相同的 16 个 BF16 形状与输入分布（各设备独立生成张量），记录 TileLang 实现的 16 条 Event 样本。每条包含 6 个 token 的 FP64 抽检、逐调用分配输出、20 次预热和 10 批 × 50 次采样，全部通过校验。
- `mhc-post-backward-gpu-ncu.jsonl` 保存 `mhc_post_bwd_cuda_kernel` 在 16 个形状上的 Nsight Compute 摘要（kernel replay、`gpu__time_duration.sum`），每组剔除 20 次预热后保留 5 次样本，全部 400 次 launch 存于 [mhc-gpu-tilelang.csv](../../docs/performance/data/mhc-gpu-tilelang.csv)。

绝对耗时对照图见 [RMSNorm](../../docs/assets/benchmark-rmsnorm.png) 与 [mHC Post Backward](../../docs/assets/benchmark-mhc.png)，跨设备完整表格见 [性能记录索引](../../docs/performance/README.md) 与 [mHC 优化方案](../../docs/operators/mhc_post_backward/optimization.md)。

## 历史 MoE 整网部署区间

`moe-fixed-capacity-historical.jsonl` 归档了双卡 Ascend 910B3 盘古 92B（INT8 专家权重、BF16 hidden）上的 5 组对比记录，记录类型为 `historical_model_device_interval`，独立于单算子 Schema。每组原生与组合路径各采一个正式窗口，取官方 msprof `task_time` 整网设备业务区间（两卡较慢一侧，保留原始微秒小数）。

组合路径包含固定容量通信、三个融合内核、独立专家并行通信组与图模式适配，统计口径为整网设备业务区间，与单算子 DeepJIT 内核实测分开存放。记录保留逐用例输出证据，其中 `suite_precision=UNRESOLVED_S7_TOKEN_MISMATCH` 标注尚未解决的长输出差异，`precision_21=NOT_RUN` 标注当前精度标准 2.1 状态，该文件不参与单算子历史最优匹配。

## DeepJIT 固定输入冒烟记录

文件名为 `<api>-npu.jsonl`，记录类型为 `deepjit_operator_smoke_bench`。每条记录保存输入形状、运行环境、非默认流逐输出误差和 10 批 Event 单次耗时，仅作历史调用开销参考，缺少原生对照时不计算加速比。具体输入与边界见[各算子说明](../../docs/operators/README.md)。

## Ascend 950DT 内核实测

单算子 msprof 原始记录存于 `*-msprof.jsonl`。9 项记录保存固定输入的参考误差、内核名、CSV 行号和 20 次测量样本，其中 Muon 非方阵耗时包含必要的布局转置，mHC Post Backward 沿用 16 组 NPU 与 GPU 记录。采集流程见[采集方法](../../docs/benchmarking.md#ascend-内核采集矩阵)。

## 同卡配对对照

首页按[算子清单](../../tools/operator_catalog.json) 选取展示记录。RMSNorm 与 mHC Post Backward 对照 CANN 主线，其余算子使用 `*-paired.jsonl` 或 `*-model.jsonl`，在同一进程内先测基线再测本库，并区分标注 CANN 原生算子与单算子拼接。每条记录保存设备任务序列、分隔符 CSV 行号、逐次耗时、误差与环境，训练算子的小尺寸与尾块回归用例保留在 `*-paired.jsonl` 中，详见[模型尺寸与方法](../../docs/benchmarking.md#模型尺寸)。

分组矩阵乘量化的 `grouped_matmul_activation_quant-model.jsonl` 记录 CANN 原生与本库的同卡 MXFP8 对照。此前的 `grouped_matmul_activation_quant-paired.jsonl` 为 BF16 展开拼接实验，仅作回归保留，不用于当前性能展示。
