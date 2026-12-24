import os
import unittest

try:
    import torch
except ImportError:
    torch = None

from xpu_kernels import engram_mhc as op
from xpu_kernels.engram_mhc_golden import engram_mhc_golden as golden


@unittest.skipIf(torch is None, "PyTorch unavailable")
class Tests(unittest.TestCase):
    def test_zero_memory_is_mixed_residual(self):
        from xpu_kernels.engram_mhc_workload import inputs
        args = list(inputs(2, 8, 6))
        args[4].zero_()
        args[2][:, 1] = 2
        y = golden(*args)
        self.assertTrue((y[:, 1] == 3).all())
        self.assertTrue((y[:, 0] == 1).all())
        block = torch.ones(32)
        expected = y / (y.square().mean((-2, -1), keepdim=True) + 1e-6).sqrt()
        torch.testing.assert_close(golden(*args, block), expected)
        with self.assertRaises(ValueError):
            op(*args)

    def test_model_shape_without_allocation(self):
        from xpu_kernels.engram_mhc_workload import inputs
        with torch.device("meta"):
            args = inputs(4096, 3584, 3840)
        with self.assertRaisesRegex(ValueError, "NPU"):
            op(*args)

    def test_cli_selection(self):
        from xpu_kernels.cli import _parser
        args = _parser().parse_args(["test", "--device", "npu", "--operator", "engram_mhc"])
        self.assertEqual(args.operator, op.__name__)

    @unittest.skipUnless(os.getenv("XPU_KERNELS_TEST_DEVICE") == "npu", "requires DeepJIT NPU environment")
    def test_non_default_stream(self):
        from xpu_kernels.cli import main
        self.assertEqual(main(["test", "--device", "npu", "--operator", "engram_mhc"]), 0)
