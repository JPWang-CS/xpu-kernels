# 正确性、Benchmark 与 Profiler

验证顺序是环境检查、后端构建、正确性测试、重复 benchmark，最后按需采集 profiler。性能记录保留设备、软件版本、输入 shape、dtype、实现、输出分配策略和采样条件，便于复现同一工作负载。

## 1. 环境与构建

从仓库根目录检查目标设备及工具链，并构建对应后端：

```bash
python -m xpu_kernels.cli check-env --backend gpu
python -m xpu_kernels.cli build --backend gpu

# NPU 运行前先手动 source 项目选定的 CANN
python -m xpu_kernels.cli check-env --backend npu
python -m xpu_kernels.cli build --backend npu
```

默认 `build --backend gpu` 构建 CUDA C++ 扩展，Triton 和 TileLang 在首次调用时编译内核。`build --backend npu` 构建共用主机扩展，设备内核在首次执行对应算子时由 DeepJIT 编译。完整安装和依赖说明见[安装指南](getting-started.md)。

## 2. 正确性

CLI 的设备测试对照对应 golden/reference。按算子和设备运行：

```bash
python -m xpu_kernels.cli test --device cuda --operator rms_norm
python -m xpu_kernels.cli test --device npu --operator rms_norm
python -m xpu_kernels.cli test --device cuda --operator mhc_post_backward
python -m xpu_kernels.cli test --device npu --operator mhc_post_backward
```

RMSNorm 测试覆盖对齐、尾部宽度及多种 dtype；mHC 测试覆盖 CPU FP64 golden、autograd 参考以及 CUDA/NPU 设备路径。GPU mHC 完整设备测试通过，检查 TND/BSND 全部四个输出、非默认 CUDA stream、`out` 写回复用，以及不支持 dtype、宽度和输出别名的输入边界。具体数值合同见[RMSNorm](operators/rms_norm/README.md)和[mHC](operators/mhc_post_backward/README.md)。

也可运行单个 correctness example 快速检查安装：

```bash
python -m xpu_kernels.cli example --device cuda --operator rms_norm --shape 128x4096
python -m xpu_kernels.cli example --device npu --operator mhc_post_backward --shape 2x1024x4x6144
```

## 3. 重复 Benchmark

RMSNorm 默认矩阵包含 48 个 shape 和 3 种 dtype。GPU 使用 `--native-reference` 时同时测量 CUDA C++、Triton、PyTorch 单算子拼接和 PyTorch 原生 RMSNorm，并为每次调用分配输出。单算子拼接的中间张量也在每次调用中创建。该策略让各实现的输出分配口径一致。下面采用预热 20 次、10 批、每批 50 次：

```bash
python -m xpu_kernels.cli bench --device cuda --native-reference \
  --warmup 20 --batches 10 --iterations-per-batch 50

python -m xpu_kernels.cli bench --device npu --native-reference \
  --warmup 20 --batches 10 --iterations-per-batch 50
```

可用 `--shapes 128x4096,129x4097` 指定 RMSNorm shape，用 `--dtypes bfloat16` 限定精度。未指定 `--native-reference` 时，库实现复用预分配输出；指定后，CUDA C++、Triton、单算子拼接和原生实现均按每次调用分配输出。结果默认写入 `results/benchmarks/`，也可用 `--output` 指定路径。benchmark 使用当前框架 stream 上的设备 Event，记录每批样本及中位数。Event 区间包含 CPU 提交间隙。

RMSNorm 计算顺序已统一为 FP32 归一化、乘权重、最后转换输出精度。历史记录保留各自的数值约定；新记录通过 `numerical_contract` 区分，不与旧约定自动比较。目标 NPU shape 可单独测量：

```bash
python -m xpu_kernels.cli bench --device npu --native-reference \
  --implementations optimized --shapes 2048x20480,4096x20480 \
  --dtypes bfloat16 --warmup 20 --batches 7 --iterations-per-batch 100
```

这里的原生基线是测试时 CANN 包中的 `torch_npu.npu_rms_norm`。性能测试前，优化实现的 `Y` 与 `rstd` 须分别通过精度标准 2.1：使用相同输入的 FP64 参考值和真实 GPU 结果进行双标杆比较。

mHC GPU 与 NPU benchmark 覆盖相同的 16 个 shape、dtype 和输入分布；两台设备分别生成张量，使用相同测试种子，不共享同一份设备输入。GPU 测量 TileKernels；NPU 对照 CANN 原生与优化实现。GPU `auto`、`optimized`、`tilelang` 均选择 TileKernels 路径，输出均在每次调用中分配；NPU 两种实现同样每次调用分配四个输出。两端使用预热 20 次、10 批、每批 50 次：

```bash
python -m xpu_kernels.cli bench --device cuda --operator mhc_post_backward \
  --implementations tilelang --warmup 20 --batches 10 --iterations-per-batch 50

python -m xpu_kernels.cli bench --device npu --operator mhc_post_backward \
  --implementations native,optimized \
  --warmup 20 --batches 10 --iterations-per-batch 50
```

两端均通过 FP64 抽样正确性检查。记录包含硬件、运行时、实现、分配策略、Event 采样及每个输出的误差。NPU kernel-only 对比使用 msprof 的 `Task Duration(us)`，与 Event 区间分表记录；跨设备性能表见[mHC 性能记录](operators/mhc_post_backward/optimization.md#实测结果)。

## 4. Profiler

Profiler 在正确性和匹配条件的重复 benchmark 之后独立运行。每次选择一个工具，输出保存在项目内 `results/profiles/`：

```bash
python -m xpu_kernels.cli profile --device cuda --operator rms_norm \
  --implementation cuda --shape 128x4096 --dtype bfloat16 \
  --tool ncu --output results/profiles/gpu-ncu

python -m xpu_kernels.cli profile --device cuda --operator rms_norm \
  --implementation triton --shape 128x4096 --dtype bfloat16 \
  --tool nsys --output results/profiles/gpu-nsys

python -m xpu_kernels.cli profile --device cuda --operator mhc_post_backward \
  --implementation tilelang --shape 2x1024x4x6144 --dtype bfloat16 \
  --tool ncu --output results/profiles/mhc-ncu

python -m xpu_kernels.cli profile --device npu --operator mhc_post_backward \
  --implementation optimized --shape 2x1024x4x6144 --dtype bfloat16 \
  --tool msprof --output results/profiles/mhc-msprof
```

NCU 对所选 CUDA C++、Triton 或 TileLang kernel 采集匹配 launch，使用 kernel replay 和 `SpeedOfLight`、`LaunchStats` section，不控制时钟或缓存。mHC GPU 的 NCU 矩阵包含 16 个 shape、每个 shape 20 次 warmup 和 5 次测量，共 400 次 launch；采集 kernel 为 `mhc_post_bwd_cuda_kernel`，16 个 shape 的 FP64 抽样正确性与 Event 测量均通过。中位数及逐次 launch 数据见 [NCU JSONL](../results/benchmarks/mhc-post-backward-gpu-ncu.jsonl) 和 [profiler CSV](performance/data/mhc-gpu-tilelang.csv)。msprof 根据已安装版本支持的参数启动。Profiler 时间用于分析 kernel，不代替重复 benchmark 的性能结论。

## 5. 记录与图表

benchmark JSONL 保存原始采样和环境信息，目录及字段说明见[记录格式](../results/benchmarks/README.md)。跨版本或不同测量方式的数据分开比较；历史最佳只与匹配的设备、实现、dtype、shape 和测量设置对照。PyTorch golden 用于数值正确性检查。

### 发布一个算子的代表结果

同一算子的分块、流水和调度方案共用一个公开 API、一个文档目录和一条[算子清单](../tools/operator_catalog.json)记录。发布时只保留胜出的优化方案，原生基线用于对照和必要的回退。先按实际负载选定典型输入，避免按加速比反选 shape。在清单中用 `category` 指定首页分组。算子优化（`optimization`）用青色圆点，融合算子（`fusion`）用紫色菱形。动图和交互页沿用同一分类。对照实现由 `baseline_label` 和实测记录确定。展开算子名可查看接口链接，点击加速比可查看优化说明，全部形状见[内核实测](performance/kernel-matrix.md)。[完整索引](operators/README.md) 展示所有行。

- 尚无独立设备测量时，填写 `api`、`summary`、`shape`、`scope`、`status`。组合路径的耗时只放在详情页。
- 只有独立耗时时，设置 `absolute_only: true`，用 `source` 指向该算子所有已验证输入的内核记录。发布前核对设备、形状、数据类型、精度输出和每组的 20 次测量。此类数据只展示绝对延迟。
- 已有原生对照时，用 `source` 指向 `results/benchmarks/` 下的同批 JSONL，指定 `dtype` 和所有已验收的 `candidates`。文件必须包含同条件的 `native` 基线。代表输入下已通过验证的实现若未列入候选，生成脚本会报错。不要把不同计时方法或不同设备的数据混在同一对照组。
- 对于 PyTorch 对照，设置 `baseline: torch`，在 `baseline_label` 和 `comparison` 中说明对照实现和适用范围。提供同批 `*-paired.jsonl`。
- 按实现合并该输入的全部重复样本，首页仅使用 msprof 逐次内核耗时（微秒），另列 NCU 数据。每个实现的轮数和样本数须匹配。在本库候选中取中位数最低的实现，平局按清单顺序。基线独立列出，保留低于 1 的加速比。其他输入和其他后端保留在算子详情页。
- 首页动图按基线耗时从低到高轮播每个算子的代表输入。横轴为基线内核耗时（μs），纵轴为基线耗时除以本库耗时，两轴均取对数刻度。只有绝对耗时的记录保留在表格中。每个参与对照的算子填写 `title`，最多两项配置 `featured: true` 生成补充柱状图。优先挑选能说明不同优化方法的代表算子。首页图与表使用同一次筛选规则，各面板独立刻度。详情页沿用完整多形状图。
- README、动图和[交互性能页](https://jpwang-cs.github.io/xpu-kernels/)共用 `tools/operator_catalog.json`。新增算子通过实测校验后默认展示。设置 `"homepage": false` 可从三处撤下该算子，算子索引和完整性能表仍保留它的记录。
- `tools/render_homepage_performance.py` 将入选算子的全部对照输入写入 `docs/benchmarks.json`。交互页按 `#<api>` 定位算子，默认显示代表输入。

推送到 `main` 后，[Benchmarks 工作流](../.github/workflows/benchmarks.yml) 自动校验并更新图表、算子表和页面数据，提交有变化的生成文件，再将 `index.html` 和 `benchmarks.json` 部署到 GitHub Pages。也可以在 Actions 中手动运行。

本地更新记录后，从仓库根目录执行以下命令。依赖只需在项目环境中安装一次。

```bash
python -m pip install -r tools/requirements-viz.txt
python tools/render_homepage_charts.py
python tools/render_homepage_charts.py --check
python tools/render_homepage_performance.py
python tools/render_homepage_performance.py --check
```

中文字体可通过 `python tools/render_homepage_charts.py --font <字体文件>` 指定。图片中的单位、计时方式、设备和实现与数据记录一致；`render_homepage_charts.py --check` 核对数据、公共样式与已保存图片，`render_homepage_performance.py --check` 一并校验 `README.md`、`docs/benchmarks.json` 及算子实测表是否与已提交记录同步。生成后检查图中文字和间距。

算子实测表与优化设计放在各自的[算子文档](operators/README.md)中，历史 RMSNorm 多 shape 数据保留在[性能索引](performance/README.md)。


## 独立 DeepJIT 算子的固定用例

在已加载 CANN 的 Ascend 950DT 环境中，下面的命令从仓库根目录执行。将算子名换成 `muon_gram_ns`、`engram_mhc`、`engram_mhc_backward` 或 `grouped_matmul_activation_quant` 可测对应固定输入。

```bash
python -m xpu_kernels.cli test --device npu --operator gemm_syrk
python -m xpu_kernels.cli bench --device npu --operator gemm_syrk --warmup 20 --batches 10 --iterations-per-batch 50 --output runs/gemm_syrk-npu.jsonl
```

首页输入规模以第一个张量的形状为主。Engram 的 K 是记忆向量宽度，分组矩阵乘的 N 是输出宽度，E 是专家数。

输入在计时前驻留设备。每次调用包含输出分配和框架调度，首次编译与主机参考计算在计时区间之外。非默认流逐输出对照参考，浮点结果检查有限性并采用 rtol 0.05、atol 0.02，量化指数逐字节比对。固定用例只说明该输入的结果，完整精度矩阵和端到端收益需分别验证。

## Ascend 内核采集矩阵

在仓库根目录手动加载匹配的 CANN 并构建 NPU 后端。以下命令以 RMSNorm 为例，输出目录须为新目录。

```bash
python -m xpu_kernels.cli build --backend npu
python -m xpu_kernels.profile_matrix --operator rms_norm --output runs/profile/rms_norm
```

同一入口可选择五项训练与量化算子和三项 MoE 算子。每种输入先校验一次，再预热 20 次，最后采集 20 次。仅统计 msprof 的目标计算内核，不计加载、输入搬运和主机等待。mHC Post Backward 沿用独立的多形状采集流程。

采集命令正常退出后，在仓库根目录执行以下命令。提取器按设备时间排序，逐组核对内核名称、精度状态和调用数，将样本和原 CSV 行号写入 `results/benchmarks/<算子>-msprof.jsonl`。不同算子使用独立目录。

```bash
python tools/extract_kernel_matrix.py runs/profile/rms_norm
python tools/render_rms_norm.py
```

Muon 非方阵的内核用时包含输出转置，行数小于列数时还包含输入转置。每次调用先累加这些任务的耗时，再对 20 次调用取中位数。`main_kernel_samples_us` 保留主内核原始样本。该口径不包含任务之间的空隙。固定输入只验证该用例，未覆盖模型端到端性能。Engram 前向使用单列非零的记忆向量，分组矩阵乘的大尺寸用例使用等长专家分组。

新增配对或只有绝对耗时的算子时，在其 `optimization.md` 中加入 `<!-- BEGIN kernel-matrix -->` 和 `<!-- END kernel-matrix -->` 标记。运行首页生成脚本时会同步更新详情页。

## 同卡配对测量

先核对目标设备上标准 CANN 的公开接口、版本和输出合同。能完成同一工作时优先使用原生实现，缺少 Python 包、调用失败或数值不一致均需排查。仅在当前环境未找到能完成相同计算的原生接口时，使用同设备单算子拼接。标签以实际执行路径为准，调用语言与算子来源分开记录。

| 算子 | 对照依据 |
| --- | --- |
| RMSNorm、mHC Post Backward | CANN 原生 RMSNorm、MhcPostBackward，后者返回四路梯度。 |
| GEMM SYRK | 当前测量只做完整自乘。PyTorch 的 `a @ a.mT` 实际下发一个 CANN MatMulV3 或 BatchMatMulV3，未计入残差。 |
| Grouped MM + GeLU + MXFP8 | [CANN 9.2 接口](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/torchapi_grouped_matmul_activation_quant.md) 同时返回量化值和共享指数。 |
| Quant Payload | 逐行量化后还要打包活动位、专家编号和 scale，普通动态量化没有这些输出。 |
| Send Slots、Owner Combine | 按本地固定槽位填零或按来源选取后加权，不能把包含跨卡通信的分发或合并算子直接当成基线。 |
| Muon Gram-NS | 归一化后按相同系数迭代五轮，单次矩阵乘只覆盖其中一步。 |
| Engram mHC 正反向 | 包含投影、门控、归一化和残差。单独的 mHC Post 或 Engram 查表不覆盖整条计算，反向复用前向缓存。 |

以上六个拼接算子通过 PyTorch Eager 调用设备端基础算子。若新版本提供等价融合接口，先重新配对采集，再替换展示记录。


使用新目录，沿用上面的 NPU 构建命令。将 gemm_syrk 换成其他训练或 MoE 算子可测对应组合基线。每个实现先对照同一份 CPU 参考并预热，再用独立的 Sin 任务分隔连续调用。统计每次调用中所有计算内核的 Task Duration 之和，排除分隔任务和主机间隙。

```bash
python -m xpu_kernels.profile_matrix --paired --operator gemm_syrk --output runs/profile/gemm_syrk
python tools/extract_paired.py runs/profile/gemm_syrk
```

### 模型尺寸

以下命令在完成 NPU 构建后运行。可将算子名替换为 muon_gram_ns、engram_mhc_backward 或 grouped_matmul_activation_quant。SYRK 按批量、行数、归约长度选取 11 种网络形状，使用密集随机 ±1 BF16 数据，逐矩阵对照 FP64 自乘舍入到 BF16 的结果。每端预热 4 次、采集 50 次。其他算子预热 20 次、采集 20 次。使用合成输入，结果仅反映对应形状的设备内核表现。

```bash
python -m xpu_kernels.profile_matrix --paired --model --operator gemm_syrk --output runs/model/gemm_syrk
python tools/extract_paired.py --model runs/model/gemm_syrk
```

发布模型矩阵时，在清单中设置 `model: true` 并选择 `<api>-model.jsonl`。提取器和主页生成器都核对全部预期尺寸，缺少任一组时停止。小矩阵、尾块和其它回归用例保留在单独的 `*-paired.jsonl` 中。MoE 的 16 个 token 是固定容量解码接口的实际规格。

组合基线使用 PyTorch Eager 在同卡运行，不包含 CPU 参考值计算。设备耗时为单次调用窗口内所有计算任务的时长之和，不包含调度间隙、数据准备、编译和通信。它不能直接换算成模型吞吐收益。对照步骤见[基线实现](../src/xpu_kernels/_profile_baselines.py)。

### CANN 分组矩阵乘激活量化

在已有匹配版本的 cann_ops_transformer 环境中手动加载 CANN，并清空自定义算子覆盖路径。基线与本库都用非转置 NZ、MXFP8、gelu_tanh、累计行尾和 scale_alg=0。权重预打包在采集区间外完成。原生调用失败时停止，不能直接用 BF16 展开实现代替。

```bash
python -m xpu_kernels.profile_matrix --paired --model --operator grouped_matmul_activation_quant --output runs/model/grouped_matmul_activation_quant
python tools/extract_paired.py --model runs/model/grouped_matmul_activation_quant
```
