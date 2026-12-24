def case():
    import torch
    from .grouped_matmul_activation_quant_golden import grouped_matmul_activation_quant_golden
    fp8 = torch.float8_e4m3fn
    values = (torch.ones(256, 256).to(fp8), torch.tensor([128, 256]),
              torch.stack([torch.ones(8, 16, 16, 32), torch.zeros(8, 16, 16, 32)]).to(fp8),
              torch.full((2, 4, 256, 2), 127, dtype=torch.uint8),
              torch.full((256, 4, 2), 127, dtype=torch.uint8))
    return values, grouped_matmul_activation_quant_golden(*values)


def additional_cases():
    import torch
    from .grouped_matmul_activation_quant_golden import grouped_matmul_activation_quant_golden
    # Distinct row groups, output columns and E8M0 exponents expose layout errors.
    x = torch.zeros(256, 256)
    x[:, 0] = 1
    x[::2, 0] = 2
    w = torch.zeros(2, 256, 256)
    w[0, 0] = torch.arange(1, 9).repeat_interleave(32)
    w[1, 0] = w[0, 0].flip(0)
    nz = w.view(2, 16, 16, 8, 32).permute(0, 3, 1, 2, 4).contiguous()
    ws = torch.full((2, 4, 256, 2), 127, dtype=torch.uint8)
    ws[1, :, :, :] = 128
    xs = torch.full((256, 4, 2), 127, dtype=torch.uint8)
    xs[::2] = 128
    values = (x.to(torch.float8_e4m3fn), torch.tensor([96, 256]), nz.to(torch.float8_e4m3fn), ws, xs)
    yield "ragged_groups_nz_scales", values, grouped_matmul_activation_quant_golden(*values)
