import os
import unittest

try:
    import torch
except ImportError:
    torch = None

from xpu_kernels import gemm_syrk as op
from xpu_kernels.gemm_syrk_golden import gemm_syrk_golden as golden


@unittest.skipIf(torch is None, "PyTorch unavailable")
class Tests(unittest.TestCase):
    def test_batched_transpose_and_asymmetric_residual(self):
        a = torch.tensor([[1., 2., 3.], [4., 5., 6.]]).unsqueeze(0)
        c = torch.tensor([[[1., 2.], [3., 4.]]])
        y = golden(a, c=c, alpha=2, beta=3)
        self.assertEqual(y.tolist(), [[[31., 70.], [73., 166.]]])
        torch.testing.assert_close(golden(a.mT, transpose_a=True), golden(a))
        with self.assertRaises(ValueError):
            op(a, c=c[0], beta=1)
        with self.assertRaises(ValueError):
            op(a, beta=1)

    def test_tail_and_zero_beta(self):
        a = torch.ones(2, 513, 3)
        self.assertTrue((golden(a, c=torch.full((2, 513, 513), float("nan"))) == 3).all())
        with self.assertRaisesRegex(ValueError, "NPU"):
            op(a)

    def test_cli_selection(self):
        from xpu_kernels.cli import _parser
        args = _parser().parse_args(["test", "--device", "npu", "--operator", "gemm_syrk"])
        self.assertEqual(args.operator, op.__name__)

    @unittest.skipUnless(os.getenv("XPU_KERNELS_TEST_DEVICE") == "npu", "requires DeepJIT NPU environment")
    def test_non_default_stream(self):
        from xpu_kernels.cli import main
        self.assertEqual(main(["test", "--device", "npu", "--operator", "gemm_syrk"]), 0)
