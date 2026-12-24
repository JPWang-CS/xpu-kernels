from .muon_gram_ns_golden import muon_gram_ns_golden


def case():
    import torch
    g = torch.randn(128, 64, generator=torch.Generator().manual_seed(41)).bfloat16()
    return (g,), muon_gram_ns_golden(g)


def additional_cases():
    import torch
    rng = torch.Generator().manual_seed(73)
    for shape in ((64, 128), (2, 128, 128), (256, 512)):
        g = torch.randn(shape, generator=rng).bfloat16()
        yield str(shape), (g,), muon_gram_ns_golden(g)
