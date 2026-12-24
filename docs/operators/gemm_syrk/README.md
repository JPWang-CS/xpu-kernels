# GEMM SYRK

```python
from xpu_kernels import gemm_syrk

gemm_syrk(a, *, c=None, alpha=1.0, beta=0.0, transpose_a=False)
```

计算 `alpha * (a @ a.mT) + beta * c`。设 `transpose_a=True` 时计算 `a.mT @ a`。支持 FP16、BF16、FP32，输入为二维矩阵或三维批量矩阵。`c` 与输出的形状和 dtype 相同，`beta` 非零时必须提供。返回新张量。

需要 Ascend 950 和[匹配的 Omni 扩展](../../getting-started.md#omni-training)。运行设备检查：

```bash
python -m xpu_kernels.cli test --device npu --operator gemm_syrk
```

[优化设计与验证范围](optimization.md)
