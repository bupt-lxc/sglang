"""FusedMoE loads fused (all-experts) checkpoint tensors under expert parallelism."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization import fp8
from sglang.srt.models.inkling_common import dense_mlp
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_EXPERTS = 8
_WIDTH = 16
_INTERMEDIATE = 32


def _distinct(shape, dtype):
    count = 1
    for size in shape:
        count *= size
    return (torch.arange(count).reshape(shape) % 251).to(dtype)


class TestFusedMoeFusedWeightLoader(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _build(self, ep_rank):
        publish(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                tp_size=2,
                ep_size=2,
                moe_runner_backend="triton",
            ),
            role="test",
            ranks=SpawnRanks(world_rank=ep_rank),
        )
        return FusedMoE(
            num_experts=_EXPERTS,
            hidden_size=_WIDTH,
            intermediate_size=_INTERMEDIATE,
            layer_id=0,
            top_k=1,
            use_weight_loader_fused=True,
        )

    def test_ep_rank_keeps_only_its_own_experts(self):
        """A gpt-oss checkpoint stores every expert in one tensor; each EP rank must
        take its slice instead of failing on an expert-count mismatch."""
        for ep_rank in range(2):
            module = self._build(ep_rank)
            self.assertEqual(module.moe_ep_size, 2)
            local = _EXPERTS // 2
            first = ep_rank * local
            w13 = _distinct(
                (_EXPERTS, 2 * _INTERMEDIATE, _WIDTH), module.w13_weight.dtype
            )
            w2 = _distinct((_EXPERTS, _WIDTH, _INTERMEDIATE), module.w2_weight.dtype)
            with self.subTest(ep_rank=ep_rank):
                module.weight_loader_fused(module.w13_weight, w13, "w13.weight", "w13")
                module.weight_loader_fused(module.w2_weight, w2, "w2.weight", "w2")
                torch.testing.assert_close(
                    module.w13_weight, w13[first : first + local], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    module.w2_weight, w2[first : first + local], rtol=0, atol=0
                )

    def test_inkling_dense_helper_loads_fused_weights(self):
        """The Inkling dense MLP loads through weight_loader_fused on a helper
        object; the helper must carry every field the loader reads."""
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=2, ep_size=2),
            role="test",
            ranks=SpawnRanks(world_rank=1),
        )
        module = dense_mlp.InklingBatchDenseMLP(2, _WIDTH, 2 * _WIDTH, 0, "shared")
        w13 = _distinct(module.w13_weight.shape, module.w13_weight.dtype)
        w2 = _distinct(module.w2_weight.shape, module.w2_weight.dtype)
        with parallel_scope(tp_rank=0, attn_tp_rank=0, attn_dp_rank=0):
            module.weight_loader_fused(module.w13_weight, w13, "w13.weight", "w13")
            module.weight_loader_fused(module.w2_weight, w2, "w2.weight", "w2")
        torch.testing.assert_close(module.w13_weight, w13, rtol=0, atol=0)
        torch.testing.assert_close(module.w2_weight, w2, rtol=0, atol=0)

    def test_tp2_padded_fp8_fused_bias_loader_matches_checkpoint_shards(self):
        """Padded FP8 w13 biases match w13_weight's width and load exact TP shards."""
        checkpoint_bias = _distinct((2, 640), torch.float32) + 1.0
        with (
            patch.object(fp8, "_use_aiter", True),
            patch.object(fused_moe_layer, "_use_aiter", True),
        ):
            for tp_rank in range(2):
                with self.subTest(tp_rank=tp_rank):
                    publish(
                        ServerArgs(
                            model_path="dummy",
                            device="cpu",
                            tp_size=2,
                            ep_size=1,
                            moe_runner_backend="triton",
                        ),
                        role="test",
                        ranks=SpawnRanks(world_rank=tp_rank),
                    )
                    module = FusedMoE(
                        num_experts=2,
                        hidden_size=16,
                        intermediate_size=320,
                        layer_id=0,
                        top_k=1,
                        quant_config=fp8.Fp8Config(is_checkpoint_fp8_serialized=False),
                        use_weight_loader_fused=True,
                        with_bias=True,
                    )
                    bias = module.w13_weight_bias
                    self.assertEqual(bias.shape, module.w13_weight.shape[:2])
                    self.assertEqual(bias.shape[1], 512)

                    module.weight_loader_fused(
                        bias, checkpoint_bias, "w13_weight_bias", "w13"
                    )

                    expected = torch.zeros_like(bias)
                    if tp_rank == 0:
                        expected.copy_(checkpoint_bias[:, :512])
                    else:
                        expected[:, :128].copy_(checkpoint_bias[:, 512:])
                    torch.testing.assert_close(bias, expected, rtol=0, atol=0)

    def test_w13_bias_width_mismatch_fails_fast(self):
        """The fused loader rejects a w13 bias whose width differs from w13_weight."""
        module = self._build(0)
        w13_width = module.w13_weight.shape[1]
        bad_width = w13_width - 1
        bad_bias = torch.nn.Parameter(
            torch.zeros(_EXPERTS // 2, bad_width), requires_grad=False
        )
        with self.assertRaisesRegex(ValueError, f"{bad_width}.*{w13_width}"):
            module.weight_loader_fused(
                bad_bias,
                torch.zeros(_EXPERTS, bad_width),
                "w13_weight_bias",
                "w13",
            )


if __name__ == "__main__":
    unittest.main()
