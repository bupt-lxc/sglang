"""Inkling's shared Triton routers keep expert ids in range on rows whose selection is a negative NaN
(inf - inf across the split-K partials, as a non-finite hidden row produces); the batch's finite rows keep
their experts."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")


def _neg_nan(dtype=torch.float32, device=None):
    bits, bit_dtype = {
        torch.float32: (0xFFC00000 - (1 << 32), torch.int32),
        torch.bfloat16: (0xFFC0 - (1 << 16), torch.int16),
        torch.float16: (0xFE00 - (1 << 16), torch.int16),
    }[dtype]
    return torch.tensor(bits, dtype=bit_dtype, device=device).view(dtype)


@pytest.mark.parametrize("bad", ["neg_nan_row", "inf_minus_inf"])
def test_route_topk_ids_stay_in_range(bad):
    from sglang.kernels.ops.moe.inkling2_route import route_topk

    torch.manual_seed(0)
    one = torch.ones((), device="cuda")
    bias = torch.randn(384, device="cuda") * 0.1
    partials = torch.randn(2, 4, 384, device="cuda")
    if bad == "neg_nan_row":
        partials[0, 2] = _neg_nan().item()
    else:
        partials[0, 2], partials[1, 2] = float("inf"), -float("inf")
    _, ids, _ = route_topk(partials, bias, 8, 8.0, one)
    assert ((ids >= 0) & (ids < 384)).all(), ids[2].tolist()
    finite = [0, 1, 3]
    ref = (torch.sigmoid(partials.sum(0)[finite]) + bias).topk(8, dim=-1).indices
    assert torch.equal(ids[finite].long().sort(-1).values, ref.sort(-1).values)


@pytest.mark.parametrize("n", [130, 250, 258])
def test_sigmoid_gate_ids_stay_in_range(n):
    """With padded expert columns (N not a multiple of the kernel's tile). At N = 130 and 258 the padded
    tile holds fewer than k experts, so the other tiles' NaNs must not lose to the padding."""
    from sglang.kernels.ops.moe.sigmoid_gate_topk_renorm import sigmoid_gate_topk_renorm

    torch.manual_seed(0)
    logits = torch.randn(4, n + 2, device="cuda")
    logits[2, :n] = _neg_nan().item()
    bias = torch.randn(n, device="cuda") * 0.1
    _, ids, _, _ = sigmoid_gate_topk_renorm(
        logits, 6, 2, 2.5, torch.ones((), device="cuda"), bias
    )
    assert ((ids >= 0) & (ids < n)).all(), ids[2].tolist()
    ref = (torch.sigmoid(logits[[0, 1, 3], :n]) + bias).topk(6, dim=-1).indices
    assert torch.equal(ids[[0, 1, 3]].long().sort(-1).values, ref.sort(-1).values)


@pytest.mark.parametrize(
    ("dtype", "n"),
    [
        (torch.float32, 258),
        (torch.bfloat16, 258),
        (torch.float16, 258),
        (torch.float32, 10),
    ],
)
def test_gate_topk_negative_nan_ids_stay_in_range(dtype, n):
    """Negative-NaN rows must not select padded columns (id >= n), while finite rows match torch.topk."""
    from sglang.kernels.ops.moe.gate_topk import gate_topk

    pos = torch.arange(n, device="cuda", dtype=torch.float32).to(dtype)
    pos[-1] = torch.finfo(dtype).max
    neg = torch.arange(-n, 0, device="cuda", dtype=torch.float32).to(dtype)
    nan_row = _neg_nan(dtype=dtype, device="cuda").expand(n)
    x = torch.stack([pos, nan_row, neg])
    values, ids = gate_topk(x, 6)
    assert ((ids >= 0) & (ids < n)).all(), ids[1].tolist()
    finite_rows = [0, 2]
    ref_values, ref_ids = torch.topk(x[finite_rows], 6, dim=-1)
    assert torch.equal(ids[finite_rows].long(), ref_ids)
    assert torch.equal(values[finite_rows], ref_values)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
