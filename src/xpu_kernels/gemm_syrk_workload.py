from .gemm_syrk_golden import gemm_syrk_golden


def case():
    import torch
    a = torch.randn(513, 512, generator=torch.Generator().manual_seed(41)).bfloat16()
    return (a,), gemm_syrk_golden(a).bfloat16()
