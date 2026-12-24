"""Finite-input reference using dense FP64 products and BF16 pre-quantization."""


def grouped_matmul_activation_quant_golden(x, group_list, weight, weight_scale, x_scale):
    import torch
    m, k = x.shape
    e, n = weight.shape[0], weight.shape[1] * 32

    def expand(codes, axis):
        return torch.exp2(codes.double() - 127).repeat_interleave(32, dim=axis)

    a = x.double() * expand(x_scale.reshape(m, k // 32), 1)
    w = weight.double().permute(0, 2, 3, 1, 4).reshape(e, k, n)
    w *= expand(weight_scale.transpose(2, 3).reshape(e, k // 32, n), 1)
    start = 0
    products = []
    for i, end in enumerate(group_list.tolist()):
        products.append(a[start:end] @ w[i])
        start = end
    z = torch.cat(products)
    activated = z * torch.sigmoid(1.595769121 * z * (1 + 0.044715 * z.square()))
    blocks = activated.bfloat16().double().reshape(m, n // 32, 32)
    codes = (blocks.abs().amax(-1).log2().floor() + 119).clamp(0, 254)
    inv = torch.where(codes == 0, 0., torch.exp2(127 - codes))
    scaled = (blocks * inv.unsqueeze(-1)).bfloat16().float().clamp(-448, 448)
    return scaled.reshape(m, n).to(x.dtype), codes.byte().reshape(m, n // 64, 2)
