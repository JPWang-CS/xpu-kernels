import os
import unittest

try:
    import torch
except ImportError:
    torch = None

from xpu_kernels import engram_mhc_backward as op
from xpu_kernels.engram_mhc_backward_golden import engram_mhc_backward_golden as golden


@unittest.skipIf(torch is None, "PyTorch unavailable")
class Tests(unittest.TestCase):
    def test_gradient_against_finite_difference(self):
        from xpu_kernels.engram_mhc_workload import inputs
        from xpu_kernels.engram_mhc_golden import engram_mhc_golden
        args = [t.double() for t in inputs(2, 4, 3)]
        dy = torch.arange(32, dtype=torch.double).reshape(2, 4, 4)
        for block in (None, torch.ones(16, dtype=torch.double)):
            grads = golden(*args, dy, *([None] * 7), block)
            self.assertEqual(len(grads), 11)
            self.assertEqual(grads[-1].numel(), 0 if block is None else 16)
            direction = torch.zeros_like(args[0])
            direction[0, 0, 1] = 1e-5
            def loss(x):
                return (engram_mhc_golden(x, *args[1:], block) * dy).sum()
            diff = (loss(args[0] + direction) - loss(args[0] - direction)) / 2e-5
            torch.testing.assert_close(grads[0][0, 0, 1], diff, atol=1e-6, rtol=1e-5)

    def test_bad_cache(self):
        from xpu_kernels.engram_mhc_workload import inputs
        args = inputs(256, 256, 256)
        with self.assertRaisesRegex(ValueError, "cache shape"):
            op(*args, *([args[0]] * 8))

    def test_cli_selection(self):
        from xpu_kernels.cli import _parser
        args = _parser().parse_args(["test", "--device", "npu", "--operator", "engram_mhc_backward"])
        self.assertEqual(args.operator, op.__name__)

    @unittest.skipUnless(os.getenv("XPU_KERNELS_TEST_DEVICE") == "npu", "requires DeepJIT NPU environment")
    def test_non_default_stream(self):
        from xpu_kernels.cli import main
        self.assertEqual(main(["test", "--device", "npu", "--operator", "engram_mhc_backward"]), 0)
