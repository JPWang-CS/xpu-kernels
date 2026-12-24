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
