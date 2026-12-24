"""Differentiate a recomputed FP64 forward independently of the supplied device caches."""
from .engram_mhc_golden import _forward


def engram_mhc_backward_golden(x, h_out, h_post, h_res, memory, key_weights, value_weights,
                               key_gamma, query_gamma, post_gamma, dy, hidden, score, gate,
                               key, value, mixed, delta, block_post_gamma=None):
    import torch
    args = (x, h_out, h_post, h_res, memory, key_weights, value_weights,
            key_gamma, query_gamma, post_gamma, block_post_gamma)
    with torch.enable_grad():
        leaves = [t.detach().cpu().double().requires_grad_() for t in args if t is not None]
        y, _ = _forward(*leaves)
        grads = torch.autograd.grad(y, leaves, dy.detach().cpu().double())
    return grads if block_post_gamma is not None else (*grads, y.new_empty(0))
