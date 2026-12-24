"""Independent CPU reference; ordinary tensor operations, no custom kernels."""


def _forward(x, h_out, h_post, h_res, memory, kw, vw, kg, qg, pg, block=None):
    import torch

    def rms(z, gamma):
        return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6) * gamma

    mixed = h_res.mT @ x + h_post.unsqueeze(-1) * h_out.unsqueeze(-2)
    hidden = mixed if block is None else rms(mixed.flatten(-2), block).reshape_as(mixed)
    key = torch.einsum("...k,rkh->...rh", memory, kw)
    value = memory @ vw
    score = (rms(key, kg) * rms(hidden, qg)).sum(-1) / x.shape[-1] ** 0.5
    gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
    delta = gate.unsqueeze(-1) * value.unsqueeze(-2)
    return hidden + rms(delta, pg), (hidden, score, gate, key, value, mixed, delta)


def engram_mhc_golden(residual_in, h_out, h_post, h_res, memory, key_weights, value_weights,
                      key_gamma, query_gamma, post_gamma, block_post_gamma=None):
    args = (residual_in, h_out, h_post, h_res, memory, key_weights, value_weights,
            key_gamma, query_gamma, post_gamma, block_post_gamma)
    return _forward(*(None if x is None else x.detach().cpu().double() for x in args))[0]
