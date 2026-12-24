from ._training import prepare


def muon_gram_ns_npu(g):
    rows, cols = g.shape[-2:]
    with prepare(g.mT if rows < cols else g) as (ext, inputs):
        physical = inputs[0].view(-1, max(rows, cols), min(rows, cols))
        if physical.data_ptr() % 32:
            physical = physical.clone()
        y = ext.muon_gram_ns([physical], [physical.new_empty(physical.shape)])[0]
        if rows == cols:
            return y.view_as(g)
        logical = y.mT.contiguous()
        if rows < cols:
            return logical.view_as(g)
        return logical.view(*g.shape[:-2], cols, rows).mT
