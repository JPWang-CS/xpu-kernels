"""Device-only PyTorch baselines for the published fixed workloads."""
import torch


def gemm_syrk(a):
    return a @ a.mT


def fused_send_slots(down, inverse, ids, active, start, end):
    local = (active[:, None] & (ids >= start) & (ids < end)).flatten()
    rows = torch.where(local, inverse, 0)
    return torch.where(local[:, None], down.index_select(0, rows.long()), 0).view(2, 16, 8, 2560)


def fused_owner_combine(slots, ids, weights, active):
    rank = torch.where(active[:, None], ids, 0).long() // 128
    selected = slots.gather(0, rank[None, :, :, None].expand(1, 16, 8, 2560))[0]
    y = (selected.float() * weights[..., None]).sum(1)
    return torch.where(active[:, None], y, 0).bfloat16()


def fused_quant_payload(x, ids, active):
    x = torch.where(active[:, None], x, 0).float()
    peak = x.abs().amax(1)
    factor = torch.full_like(peak, 127.) / torch.where(peak == 0, 1., peak)
    q = (x * factor[:, None]).round().clamp(-128, 127).to(torch.int8)
    scale = (peak != 0).float() / factor
    payload = q.new_zeros((16, 2624))
    payload[:, :2560] = q
    payload[:, 2560:2564] = scale.contiguous().view(torch.int8).reshape(16, 4)
    payload[:, 2564:2596] = torch.where(active[:, None], ids, 0).contiguous().view(torch.int8)
    payload[:, 2596] = active.to(torch.int8)
    return payload, scale


def muon_gram_ns(g):
    flip = g.size(-2) > g.size(-1)
    x = g.mT if flip else g
    x = x / (torch.linalg.vector_norm(x.float(), dim=(-2, -1), keepdim=True) + 1e-7)
    x = x.bfloat16()
    for a, b, c in ((4.0848, -6.8946, 2.927), (3.9505, -6.3029, 2.6377),
                    (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
                    (2.8366, -3.0525, 1.2012)):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.mT if flip else x


def _norm(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def engram_mhc(x, out, post, res, mem, kw, vw, kg, qg, pg):
    hidden = res.mT @ x.float() + post.unsqueeze(-1) * out.unsqueeze(-2)
    key = torch.matmul(mem, kw).transpose(0, 1).float()
    value = mem @ vw
    score = ((_norm(key) * kg) * (_norm(hidden) * qg)).sum(-1) / x.size(-1)**0.5
    gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
    delta = gate.unsqueeze(-1) * value.unsqueeze(-2)
    return (hidden + _norm(delta) * pg).bfloat16()


def engram_mhc_backward(x, out, post, res, mem, kw, vw, kg, qg, pg, dy,
                        hidden, score, gate, key, value, mixed, delta):
    def norm_grad(z, gamma, grad):
        r = torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
        u = z * r
        w = grad * gamma
        return r * (w - u * (u * w).mean(-1, keepdim=True)), grad * u

    dd, dpg = norm_grad(delta.float(), pg, dy.float())
    dv = (dd * gate[..., None]).sum(1).bfloat16()
    dg = (dd * value[:, None]).sum(-1)
    ds = dg * gate * (1 - gate) * 0.5 * score.abs().clamp_min(1e-6).rsqrt()
    ds = torch.where(score.abs() >= 1e-6, ds, 0)[..., None] / x.size(-1)**0.5
    dk, dkg = norm_grad(key.float(), kg, ds * _norm(hidden.float()) * qg)
    dh, dqg = norm_grad(hidden.float(), qg, ds * _norm(key.float()) * kg)
    dh = dh + dy
    dk = dk.transpose(0, 1).bfloat16()
    dm = (dk @ kw.mT).sum(0) + dv @ vw.mT
    return ((res @ dh).bfloat16(), (dh * post[..., None]).sum(1).bfloat16(),
            (dh * out[:, None]).sum(-1), x.float() @ dh.mT, dm, mem.mT @ dk,
            mem.mT @ dv, dkg.sum(0).bfloat16(), dqg.sum(0).bfloat16(),
            dpg.sum((0, 1)), x.new_empty(0, dtype=torch.float32))


def prepare_grouped_native(values, args):
    """Reconstruct the logical matrix once and prepack the same NZ inputs for CANN."""
    import os
    import torch_npu
    import cann_ops_transformer
    if os.environ.get("ASCEND_CUSTOM_OPP_PATH"):
        raise RuntimeError("disable custom operator overlays for CANN profiling")
    x, groups, _, ws, xs = args
    weight = values[2]
    e, blocks, tiles, _, _ = weight.shape
    dense = weight.permute(0, 2, 3, 1, 4).reshape(e, tiles * 16, blocks * 32)
    torch_npu.npu.config.allow_internal_format = True
    nz = torch_npu.npu_format_cast(dense.to("npu"), 29)
    if torch_npu.get_npu_format(nz) != 29:
        raise RuntimeError("CANN requires NZ weights")
    return x, groups, nz, ws.view(torch.int8), xs.view(torch.int8)


def grouped_matmul_activation_quant(x, group_list, weight, weight_scale, x_scale):
    import torch_npu
    import cann_ops_transformer
    y, scale = cann_ops_transformer.grouped_matmul_activation_quant(
        x, group_list, [weight], [weight_scale], "gelu_tanh",
        x_scale=x_scale, group_list_type=0, quant_mode="mx",
        y_dtype=torch.float8_e4m3fn, round_mode="rint", scale_alg=0, dst_type_max=0.,
        weight_scale_dtype=torch_npu.float8_e8m0fnu, x_scale_dtype=torch_npu.float8_e8m0fnu)
    return y, scale.view(torch.uint8)
