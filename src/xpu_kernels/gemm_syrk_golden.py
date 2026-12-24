from __future__ import annotations


def gemm_syrk_golden(a, *, c=None, alpha=1.0, beta=0.0, transpose_a=False):
    """Independent pure PyTorch float64 CPU golden for SYRK.

    Computes ``alpha * (A @ A.mT) + beta * C`` when ``transpose_a`` is False,
    or ``alpha * (A.mT @ A) + beta * C`` when ``transpose_a`` is True.
    Supports 2D and batched inputs; ``c`` is treated as a full (possibly
    asymmetric) matrix and skipped when ``beta == 0``.
    """
    import torch

    with torch.no_grad():
        a_f64 = a.detach().to(device="cpu", dtype=torch.float64)
        if a_f64.ndim < 2:
            raise ValueError(
                f"Expected `a` to have at least 2 dimensions, got shape {tuple(a_f64.shape)}"
            )

        operand = a_f64.mT if transpose_a else a_f64
        m = operand.shape[-2]
        if alpha == 0 or operand.shape[-1] == 0:
            out = operand.new_zeros((*operand.shape[:-2], m, m))
        else:
            out = float(alpha) * (operand @ operand.mT)

        beta_f = float(beta)
        if beta_f != 0.0:
            if c is None:
                raise ValueError("`c` must be provided when `beta` is non-zero")
            c_f64 = c.detach().to(device="cpu", dtype=torch.float64)
            if c_f64.shape != out.shape:
                raise ValueError("c must match the output shape")
            out = out + beta_f * c_f64

        return out
