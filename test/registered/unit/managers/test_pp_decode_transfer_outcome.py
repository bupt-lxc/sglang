"""PP consensus on the outcome of PD decode KV transfers.

Each PP stage of a disaggregated decode receives the KV of its own layers. A
prefill abort that lands after the first prefill stage finished sending fails
only the later decode stages, so the stages must agree not only on which
transfers concluded but also on whether each one failed, and a failure on one
stage must reach every stage down the release chain.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.conn import KVTransferError
from sglang.srt.disaggregation.decode import DecodeTransferQueue
from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue, leaving_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _stage(first_rank: bool, succeeded, failed, prev=None):
    """A PP stage whose own receivers report `succeeded` / `failed` rids."""
    return SimpleNamespace(
        pp_group=SimpleNamespace(is_first_rank=first_rank),
        disagg_decode_transfer_queue=SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING)
        ),
        get_rids=lambda queue, is_send, *groups: (list(succeeded), list(failed)),
        _pp_recv_pyobj_from_prev_stage=lambda: prev,
    )


def _consensus(stage):
    return SchedulerPPMixin._pp_pd_get_decode_transferred_ids(stage)


class TestPPDecodeTransferOutcomeConsensus(CustomTestCase):
    def test_first_stage_reports_its_own_outcomes(self):
        stage = _stage(first_rank=True, succeeded=["a"], failed=["b"])
        self.assertEqual(_consensus(stage), {"a": False, "b": True})

    def test_failure_on_any_stage_fails_the_transfer_on_every_stage(self):
        stage1 = _stage(
            first_rank=False,
            succeeded=["c"],
            failed=["r"],
            prev={"r": False, "c": False},
        )
        self.assertEqual(_consensus(stage1), {"r": True, "c": False})
        stage2 = _stage(first_rank=False, succeeded=["r"], failed=[], prev={"r": True})
        self.assertEqual(_consensus(stage2), {"r": True})

    def test_only_transfers_concluded_on_every_stage_are_released(self):
        stage = _stage(
            first_rank=False, succeeded=["a", "b"], failed=[], prev={"b": False}
        )
        self.assertEqual(_consensus(stage), {"b": False})


class _Receiver:
    def __init__(self, poll):
        self._poll = poll
        self.abort_notified = False
        self.cleared = False

    def poll(self):
        return self._poll

    def clear(self):
        self.cleared = True

    def failure_exception(self):
        raise KVTransferError(
            7, "Failed due to an unknown reason from another rank", True
        )


def _decode_req(rid, poll):
    return SimpleNamespace(
        req=FakeReq(
            rid=rid, bootstrap_room=7, return_logprob=False, finished_reason=None
        ),
        kv_receiver=_Receiver(poll),
        metadata_buffer_index=1,
        hicache_restore_status=None,
        host_staged=False,
        pending_metadata=None,
    )


def _transfer_queue(decode_reqs):
    queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
    queue.queue = decode_queue(ListKind.PD_RECEIVING, decode_reqs)
    queue.enable_staging = False
    queue.enable_host_receive = False
    queue.enable_deferred_kv_release = False
    queue.gloo_group = MagicMock()
    queue.req_to_metadata_buffer_idx_allocator = MagicMock()
    queue.tp_rank = 0
    queue.tree_cache = MagicMock()
    queue.metadata_buffers = MagicMock()
    queue._clean_hicache_prefetch_resources = MagicMock()
    queue._commit_transfer_to_req = MagicMock()
    queue._record_transfer_failure = MagicMock()
    queue.request_retirer = leaving_retirer()
    queue.scheduler = SimpleNamespace(
        enable_decode_hicache=False,
        enable_hisparse=False,
        metrics_reporter=SimpleNamespace(enable_metrics=False),
        output_streamer=SimpleNamespace(stream_output=MagicMock()),
    )
    return queue


class _PopTransferredCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        # The release collective sizes itself from the gloo group; answer as one rank.
        for target, kwargs in (
            ("torch.distributed.get_world_size", {"return_value": 1}),
            (
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                {
                    "side_effect": lambda pollers, group, **kw: [
                        p.poll() for p in pollers
                    ]
                },
            ),
            ("sglang.srt.disaggregation.decode.prepare_abort", {}),
        ):
            patcher = patch(target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)


class TestPopTransferredFollowsConsensusOutcome(_PopTransferredCase):
    def test_consensus_failure_overrides_a_local_success(self):
        admitted = _decode_req("s", KVPoll.Success)
        failed_elsewhere = _decode_req("f", KVPoll.Success)
        not_yet_agreed = _decode_req("h", KVPoll.Success)
        queue = _transfer_queue([admitted, failed_elsewhere, not_yet_agreed])

        reqs, outcomes = queue.move_transferred_with_outcomes(
            IndexedReqList(ListKind.WAITING), {"s": False, "f": True}
        )

        self.assertEqual(reqs, [admitted.req])
        self.assertEqual(outcomes, {"s": False, "f": True})
        self.assertEqual(list(queue.queue.items()), [not_yet_agreed])
        queue._commit_transfer_to_req.assert_called_once_with(admitted)
        queue.request_retirer.release.assert_called_once_with(
            failed_elsewhere.req, checkpoint=False
        )
        queue._record_transfer_failure.assert_called_once_with(
            "Failed due to an unknown reason from another rank"
        )

    def test_local_failure_is_reported_downstream(self):
        failed_here = _decode_req("f", KVPoll.Failed)
        queue = _transfer_queue([failed_here])

        reqs, outcomes = queue.move_transferred_with_outcomes(
            IndexedReqList(ListKind.WAITING), {"f": False}
        )

        self.assertEqual(reqs, [])
        self.assertEqual(outcomes, {"f": True})
        self.assertEqual(list(queue.queue.items()), [])

    def test_non_pp_path_keeps_the_request_list(self):
        admitted = _decode_req("s", KVPoll.Success)
        queue = _transfer_queue([admitted])
        self.assertEqual(
            queue.move_transferred(IndexedReqList(ListKind.WAITING)), [admitted.req]
        )


class TestHostStagedLandedCount(_PopTransferredCase):
    """Host-staged transfers whose KV landed but that the device does not admit
    are counted for /v1/loads; the count covers only the last pass."""

    def _host_queue(self, admit: bool):
        landed = _decode_req("l", KVPoll.Success)
        landed.host_staged = True
        pending = _decode_req("p", KVPoll.WaitingForInput)
        pending.host_staged = True
        queue = _transfer_queue([landed, pending])
        queue.enable_host_receive = True
        prealloc = MagicMock()
        prealloc.allocate_host_staged.return_value = admit
        queue.scheduler.disagg_decode_prealloc_queue = prealloc
        return queue, landed, pending

    def test_landed_transfer_the_device_refuses_is_counted(self):
        queue, landed, pending = self._host_queue(admit=False)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        self.assertEqual(queue.num_host_staged_landed, 1)
        self.assertEqual(list(queue.queue.items()), [landed, pending])

    def test_admitted_transfer_is_not_counted(self):
        queue, landed, pending = self._host_queue(admit=True)
        self.assertEqual(
            queue.move_transferred(IndexedReqList(ListKind.WAITING)), [landed.req]
        )
        self.assertEqual(queue.num_host_staged_landed, 0)
        self.assertEqual(list(queue.queue.items()), [pending])


class _PPDecodeLastStage(SchedulerPPMixin):
    def __init__(self):
        self.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=True)
        self.device = "cpu"
        self.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        self._pp_stage_capacity_initialized = True
        self.invariant_checker = SimpleNamespace(run=lambda *args: None)
        self.waiting_queue = []
        self.disagg_decode_prealloc_queue = SimpleNamespace(queue=[])
        self.disagg_decode_transfer_queue = SimpleNamespace(queue=[])
        self.on_idle = lambda: None
        self.steps = 0
        self.sent = []
        self.shutdown_finished = False

    def increment_scheduler_iterations(self):
        self.steps += 1
        if self.steps > 6:
            raise AssertionError("PP decode shutdown did not converge")

    def _pp_ingest_requests(self):
        return []

    def _pp_may_launch(self):
        if self.steps <= 2:
            return True
        self.gracefully_exit = True
        return False

    def _pp_pd_get_retract_ids(self, mb_id):
        return [f"retract-{mb_id}"]

    def _pp_pd_get_prealloc_ids(self):
        return [[f"prealloc-{self.steps - 1}"], []]

    def _pp_pd_get_decode_transferred_ids(self):
        return {f"transfer-{self.steps - 1}": False}

    def get_next_disagg_decode_batch_to_run(self, running_batch):
        return SimpleNamespace(running_batch=running_batch, batch_to_run=None)

    def _flush_staging_scatters(self):
        pass

    def _pp_commit_send_output_work_and_preprocess_output_tensors(
        self, next_first_rank_mb_id, next_mb_id
    ):
        return None, None, None

    def _pp_commit_proxy_send_work(self):
        pass

    def _pp_send_pyobj_to_next_stage(self, data, async_send=False, tag=0):
        self.sent.append((self.steps, data))
        return []

    def _pp_recv_pyobj_from_prev_stage(self, tag=0):
        return ["relayed"]

    def process_retract_queue(self, retract_rids):
        return retract_rids

    def process_prealloc_queue(self, prealloc_rids):
        return prealloc_rids

    def process_decode_transfer_queue(self, release_rids):
        return release_rids

    def _pp_finish_shutdown(self):
        self.shutdown_finished = True


class TestPPDecodeTransferOutcomePipelined(CustomTestCase):
    def test_async_depth_consensus_uses_the_matching_microbatch_slot(self):
        """With pp_async_batch_depth > 0, the last PP stage sends consensus IDs
        from next_first_rank_mb_id rather than the current iteration, including
        during shutdown drain when may_launch is False."""
        stage = _PPDecodeLastStage()
        parallel = SimpleNamespace(pp_size=2, pp_async_batch_depth=1)
        disagg = SimpleNamespace(
            disaggregation_mode="decode",
            disaggregation_decode_enable_offload_kvcache=False,
        )
        with (
            patch.object(scheduler_pp_mixin, "get_parallel", lambda: parallel),
            patch.object(scheduler_pp_mixin, "get_disagg", lambda: disagg),
        ):
            stage.event_loop_pp_disagg_decode()

        self.assertEqual(
            stage.sent,
            [
                (2, ["retract-0"]),
                (2, [["prealloc-0"], []]),
                (2, {"transfer-0": False}),
                (3, ["retract-1"]),
                (3, [["prealloc-1"], []]),
                (3, {"transfer-1": False}),
            ],
        )
        self.assertTrue(stage.shutdown_finished)


if __name__ == "__main__":
    unittest.main()
