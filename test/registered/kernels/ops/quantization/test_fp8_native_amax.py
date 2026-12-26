import os
import subprocess
import sys
from unittest import mock

import pytest
import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")

_CPU_CHECK = r"""
import importlib
from types import SimpleNamespace
from unittest import mock

import torch

with (
    mock.patch("sglang.srt.utils.is_hip", return_value=True),
    mock.patch(
        "torch.cuda.get_device_properties",
        return_value=SimpleNamespace(gcnArchName="gfx942"),
    ),
):
    kernels = importlib.import_module("sglang.kernels.ops.quantization.fp8_kernel")


class ValueOnlyReduction:
    def __init__(self, tensor):
        self.tensor = tensor

    def amax(self, *args, **kwargs):
        return self.tensor.amax(*args, **kwargs)

    def max(self, *args, **kwargs):
        raise AssertionError("index-producing max reduction was used")


x = torch.tensor([[1.0, -3.0, 2.0], [0.0, 0.0, 0.0]])
output = torch.empty_like(x, dtype=kernels.fp8_dtype)
scale = torch.empty((2, 1), dtype=torch.float32)
original_abs = torch.Tensor.abs
with mock.patch.object(
    torch.Tensor,
    "abs",
    lambda self: ValueOnlyReduction(original_abs(self)),
):
    kernels._native_dynamic_per_token_quant_fp8(output, x, scale)
    per_tensor_scale = torch.empty(1, dtype=torch.float32)
    kernels._native_dynamic_per_tensor_quant_fp8(output, x, per_tensor_scale)

expected_scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / kernels.fp8_max
torch.testing.assert_close(scale, expected_scale)
torch.testing.assert_close(
    per_tensor_scale, x.abs().amax().clamp_min(1e-12).reshape(1) / kernels.fp8_max
)

zero = torch.zeros((2, 3), dtype=torch.float16)
expected_zero_scale = torch.tensor(1e-12 / kernels.fp8_max, dtype=torch.float32)
with mock.patch.object(kernels, "_use_aiter", False):
    for per_token in (True, False):
        zero_out, zero_scale = kernels.scaled_fp8_quant(
            zero, use_per_token_if_dynamic=per_token
        )
        assert (zero_out.float() == 0).all()
        torch.testing.assert_close(
            zero_scale,
            expected_zero_scale.expand_as(zero_scale),
            rtol=1e-6,
            atol=0,
        )

    for mode_scale, per_token in (
        (None, True),
        (None, False),
        (torch.tensor(2.0, dtype=torch.float32), False),
    ):
        unpadded_out, unpadded_scale = kernels.scaled_fp8_quant(
            x, scale=mode_scale, use_per_token_if_dynamic=per_token
        )
        padded_out, padded_scale = kernels.scaled_fp8_quant(
            x,
            scale=mode_scale,
            num_token_padding=4,
            use_per_token_if_dynamic=per_token,
        )
        assert padded_out.shape == (4, x.shape[1])
        assert torch.equal(
            padded_out[: x.shape[0]].view(torch.uint8), unpadded_out.view(torch.uint8)
        )
        if mode_scale is None:
            assert padded_scale.shape == ((4, 1) if per_token else (1,))
            assert torch.equal(
                padded_scale[: x.shape[0]] if per_token else padded_scale,
                unpadded_scale,
            )
"""


def test_native_fp8_fallback_uses_value_only_reduction():
    """Native HIP FP8 fallback uses amax, avoids FP16 zero NaNs, and handles padding."""
    result = subprocess.run(
        [sys.executable, "-c", _CPU_CHECK],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_native_fp8_static_0d_scale_on_hip():
    """Native HIP FP8 static quant keeps FP16 zeros finite with a 0-D FP32 scale."""
    if not is_hip():
        pytest.skip("requires HIP device")

    from sglang.kernels.ops.quantization import fp8_kernel as kernels

    zero = torch.zeros((2, 3), device="cuda", dtype=torch.float16)
    tiny_scale = torch.tensor(1e-12, device="cuda", dtype=torch.float32)
    with mock.patch.object(kernels, "_use_aiter", False):
        out, _ = kernels.scaled_fp8_quant(zero, scale=tiny_scale)
    assert (out.float() == 0).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
