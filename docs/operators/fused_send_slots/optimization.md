# Send Slots 优化方案

按 token 分核先校验 `gathered_active` 与本卡专家区间，命中时才从 `down_proj` 读取对应行，其余槽位直接在片上填 0，省去非本卡数据的无效搬运和二次掩码。

[接口与示例](README.md) · [实测结果](#实测结果) · [精度验证](#精度验证)

## 计算与瓶颈

在 `256×2560` 输入（32 个汇总 token、每 token 8 个槽位）上，[PyTorch 对照实现](../../../src/xpu_kernels/_profile_baselines.py)先生成局部专家布尔掩码，再用 `torch.where` 替换无效索引，接着通过 `index_select` 从 `down_proj` 拉取全部 256 行，最后再次用 `torch.where` 把非本卡槽位清零并 reshape 成 `2×16×8×2560`。非本卡槽位也经历了全局内存（GM）读入和二次覆盖，额外产生多份中间张量搬运。

![量化打包、固定槽位与加权合并的数据流](../fused_quant_payload/figures/dataflow.png)

图中 K1、K2、K3 对应 `fused_quant_payload`、`fused_send_slots`、`fused_owner_combine`。

## 优化方案

[设备内核](../../../kernels/include/xpu_kernels/fused_send_slots/kernel.hpp) 设 `pairsPerBlock = 8`，启动 32 个 Vector 核，每核负责 1 个 token 的 8 个槽位，共覆盖 256 个槽位。主机侧检查与调度见 [csrc/ascend/fused_send_slots.cpp](../../../csrc/ascend/fused_send_slots.cpp)。

以全局槽位 `p = 10` 为例，它属于 `t = 10 // 8 = 1` 号 token 的槽位 `k = 10 % 8 = 2`（从 0 编号），由 1 号核（`pBegin = 8`、`pEnd = 16`）处理。该核先一次性将这 8 个槽位的 `inverse_index`、`route_ids` 和 1 号 token 的 `gathered_active` 搬入统一缓冲区（UB），再逐槽判断。

```cpp
const uint32_t t = p / 8;
const bool isLocal = act && (ridV >= expertStart) && (ridV < expertEnd);
// isLocal: read down_proj[inverse_index[p]]; otherwise fill zero.
```

只有 `gathered_active[1]` 非零且 `route_ids[10]` 落在 `[expertStart, expertEnd)` 内时，内核才从 GM 读取 `down_proj[inverse_index[10]]` 的 2560 个 BF16 元素（5120 字节）。若 token 非活动或专家编号不在本卡区间，内核直接在 UB 填 0 并写出，跳过 `down_proj` 的 GM 读取。

固定容量输出的逻辑体积仍为 `2×16×8×2560×2` 字节（1.25 MiB），包含本卡有效块和零槽位，跨卡实际传输量由上层 AllToAll 决定。核内当前在 `rowInQue` 与 `rowOutQue` 之间做了一次片上拷贝，未使用双缓冲预取。

## 实测结果

在 Ascend 950DT BF16 `256×2560` 输入上，单算子拼接（10 个设备任务）中位数为 22.52 μs，融合内核（1 个设备任务）为 3.46 μs，加速 6.51×。

<!-- BEGIN kernel-matrix -->
### Ascend 950DT · BF16

PyTorch 用专家范围和活动标记构造掩码，再用 index_select 收集槽位并填零。

| 输入规模 | 单算子拼接 (μs) | XPU (μs) | 加速比 |
| :--- | ---: | ---: | ---: |
| 256×2560 | 22.52 | 3.46 | 6.51× |

校验输出后预热 20 次。表中耗时为 msprof 记录的后续 20 次调用的内核耗时中位数。

[逐次样本与精度](../../../results/benchmarks/fused_send_slots-paired.jsonl) · [复现方法](../../benchmarking.md#同卡配对测量)
<!-- END kernel-matrix -->

## 精度验证

[独立参考](../../../src/xpu_kernels/fused_send_slots_golden.py) 核对槽位布局、本卡专家区间判断与零槽位写入。设备实现保持固定槽位的读取与写出顺序，固定输入 `256×2560` 与参考逐元素一致。

整网组合路径的历史设备区间与验证状态记录在 [Owner Combine 优化方案](../fused_owner_combine/optimization.md#实测结果) 中。
