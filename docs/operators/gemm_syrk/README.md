# GEMM SYRK

```python
from xpu_kernels import gemm_syrk

gemm_syrk(a, *, c=None, alpha=1.0, beta=0.0, transpose_a=False)
```

计算 `alpha * (a @ a.mT) + beta * c`。设 `transpose_a=True` 时计算 `a.mT @ a`。支持 FP16、BF16、FP32，输入为二维矩阵或三维批量矩阵。`c` 与输出的形状和 dtype 相同，`beta` 非零时必须提供。返回新张量。

在 Ascend 950 上配置 [DeepJIT 环境](../../getting-started.md#training)，再运行设备检查。

```bash
python -m xpu_kernels.cli test --device npu --operator gemm_syrk
python -m xpu_kernels.cli bench --device npu --operator gemm_syrk --warmup 20 --batches 10 --iterations-per-batch 50
```

[优化设计与验证范围](optimization.md)
