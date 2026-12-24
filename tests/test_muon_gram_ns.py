import os
import unittest

try:
    import torch
except ImportError:
    torch = None

from xpu_kernels import muon_gram_ns as op
from xpu_kernels.muon_gram_ns_golden import muon_gram_ns_golden as golden


@unittest.skipIf(torch is None, "PyTorch unavailable")
class Tests(unittest.TestCase):
    def test_short_axis_and_zero(self):
        g = torch.randn(2, 7, 11, generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(golden(g).mT, golden(g.mT))
        self.assertEqual(golden(torch.zeros(5, 3)).count_nonzero().item(), 0)
        torch.testing.assert_close(golden(g)[1], golden(g[1]))

    def test_validation(self):
        for g in (torch.empty(65, 128).bfloat16(), torch.empty(64, 128), torch.empty(0, 64, 64).bfloat16()):
            with self.assertRaises(ValueError):
                op(g)
        with self.assertRaisesRegex(ValueError, "NPU"):
            op(torch.empty(128, 64, dtype=torch.bfloat16).mT)

    def test_cli_selection(self):
        from xpu_kernels.cli import _parser
        args = _parser().parse_args(["test", "--device", "npu", "--operator", "muon_gram_ns"])
        self.assertEqual(args.operator, op.__name__)

    @unittest.skipUnless(os.getenv("XPU_KERNELS_TEST_DEVICE") == "npu", "requires DeepJIT NPU environment")
    def test_non_default_stream(self):
        from xpu_kernels.cli import main
        self.assertEqual(main(["test", "--device", "npu", "--operator", "muon_gram_ns"]), 0)
