def case():
    import torch
    from .grouped_matmul_activation_quant_golden import grouped_matmul_activation_quant_golden
    fp8 = torch.float8_e4m3fn
    values = (torch.ones(256, 256).to(fp8), torch.tensor([128, 256]),
              torch.stack([torch.ones(8, 16, 16, 32), torch.zeros(8, 16, 16, 32)]).to(fp8),
              torch.full((2, 4, 256, 2), 127, dtype=torch.uint8),
              torch.full((256, 4, 2), 127, dtype=torch.uint8))
    return values, grouped_matmul_activation_quant_golden(*values)
