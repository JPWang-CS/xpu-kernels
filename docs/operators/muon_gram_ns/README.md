# Muon Gram-NS

```python
from xpu_kernels import muon_gram_ns

muon_gram_ns(g)
```

对各矩阵做五轮 Newton–Schulz 正交化，输出与 `g` 同形同类型。`g` 为 2 至 8 维 BF16，最后两维均为 64 的正整数倍且不超过 65408，前导维乘积为 1 至 65535。高矩阵的返回值可能是转置视图。

在 Ascend 950 上配置 [DeepJIT 环境](../../getting-started.md#training)，再运行设备检查。

```bash
python -m xpu_kernels.cli test --device npu --operator muon_gram_ns
python -m xpu_kernels.cli bench --device npu --operator muon_gram_ns --warmup 20 --batches 10 --iterations-per-batch 50
```

[优化设计与验证范围](optimization.md)
