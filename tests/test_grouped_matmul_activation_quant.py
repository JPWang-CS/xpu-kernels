import unittest

import torch
from xpu_kernels import grouped_matmul_activation_quant as run
from xpu_kernels.grouped_matmul_activation_quant_workload import case


class GroupedQuantTests(unittest.TestCase):
    def test_group_boundary_and_scale(self):
        values, (y, scales) = case()
        self.assertEqual(scales.shape, (256, 4, 2))
        self.assertTrue((y[:128].float() == 256).all())
        self.assertTrue((scales[:128] == 127).all())
        self.assertFalse(y[128:].float().any())
        self.assertFalse(scales[128:].any())
        with self.assertRaisesRegex(ValueError, "NPU"):
            run(*values)

    def test_reject_invalid_metadata(self):
        (x, groups, w, ws, xs), _ = case()
        for endpoints in ([-1, 256], [257, 256], [0, 255]):
            with self.assertRaisesRegex(ValueError, "cumulative"):
                run(x, torch.tensor(endpoints), w, ws, xs)
        with self.assertRaisesRegex(ValueError, "shapes"):
            run(x, groups, w, ws, xs[:, :1])
