# Muon Gram-NS

```python
from xpu_kernels import muon_gram_ns

muon_gram_ns(g)
```

对各矩阵做五轮 Newton–Schulz 正交化，输出与 `g` 同形同类型。`g` 为 2 至 8 维 BF16，最后两维均为 64 的正整数倍且不超过 65408，前导维乘积为 1 至 65535。高矩阵的返回值可能是转置视图。

需要 Ascend 950 和[匹配的 Omni 扩展](../../getting-started.md#omni-training)。运行设备检查：

```bash
python -m xpu_kernels.cli test --device npu --operator muon_gram_ns
```

[优化设计与验证范围](optimization.md)
