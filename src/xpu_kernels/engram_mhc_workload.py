def inputs(t, h, k):
    import torch
    def ones(*dims):
        return torch.ones(*dims, dtype=torch.bfloat16)
    memory = torch.zeros(t, k, dtype=torch.bfloat16)
    memory[:, 0] = 1
    kw = torch.zeros(4, k, h, dtype=torch.bfloat16)
    kw[:, 0, :] = 1
    return (ones(t, 4, h), ones(t, h), torch.zeros(t, 4),
            torch.eye(4).repeat(t, 1, 1), memory, kw, kw[0].clone(),
            ones(4, h), ones(4, h), torch.ones(h))


def case():
    from .engram_mhc_golden import engram_mhc_golden
    args = inputs(1024, 3584, 3840)
    # Identical tokens and a one-hot memory vector allow a single-column reference.
    small = [x[:1] for x in args[:4]] + [args[4][:1, :1], args[5][:, :1], args[6][:1], *args[7:]]
    return args, engram_mhc_golden(*small).expand_as(args[0])


def additional_cases():
    import torch
    from .engram_mhc_golden import engram_mhc_golden
    # One nonzero memory column keeps the reference exact without a dense host GEMM.
    args = list(inputs(1024, 3584, 3840))
    rng = torch.Generator().manual_seed(73)
    args[0] = torch.rand(args[0].shape, generator=rng).bfloat16()
    args[2] = torch.rand(args[2].shape, generator=rng)
    args[4][:, 0] = torch.linspace(0.5, 1.5, 1024)
    small = [*args[:4], args[4][:, :1], args[5][:, :1], args[6][:1], *args[7:]]
    yield "varying_tokens", args, engram_mhc_golden(*small)
