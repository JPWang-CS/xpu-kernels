from .gemm_syrk_golden import gemm_syrk_golden


def case():
    import torch
    a = torch.randn(513, 512, generator=torch.Generator().manual_seed(41)).bfloat16()
    return (a,), gemm_syrk_golden(a).bfloat16()


def additional_cases():
    import torch
    rng = torch.Generator().manual_seed(73)
    for shape in ((2, 256, 512), (2624, 7168)):
        a = torch.randn(shape, generator=rng).bfloat16()
        yield str(shape), (a,), gemm_syrk_golden(a)
