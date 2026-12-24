from __future__ import annotations


def muon_gram_ns_golden(g):
    """Independent pure PyTorch float64 CPU golden for 5-step Muon Newton-Schulz."""
    import torch

    coeffs = (
        (4.0848, -6.8946, 2.927),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    )

    with torch.no_grad():
        x = g.detach().to(device="cpu", dtype=torch.float64)
        if x.ndim < 2:
            raise ValueError(
                f"Expected `g` to have at least 2 dimensions, got shape {tuple(x.shape)}"
            )

        frob_norm = torch.linalg.matrix_norm(x, ord="fro", dim=(-2, -1), keepdim=True)
        x = x / (frob_norm + 1e-7)

        transposed = x.shape[-2] > x.shape[-1]
        if transposed:
            x = x.mT

        for a, b, c in coeffs:
            gram = x @ x.mT
            b_mat = b * gram + c * (gram @ gram)
            x = a * x + b_mat @ x

        if transposed:
            x = x.mT

        return x
