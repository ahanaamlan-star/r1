"""Tests for CheckpointManager, ReplayEngine ordering/idempotency, and RecoveryOrchestrator."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from tsd_shdt.checkpoint_manager import CheckpointManager
from tsd_shdt.container_healer import ContainerHealer, InProcessWorkerDriver
from tsd_shdt.dt_worker_core import DTWorkerCore
from tsd_shdt.models import BaselineMode, QuarantineStatus, RecoveryState, TelemetryEvent, TrustConfig, canonical_payload_hash
from tsd_shdt.recovery_orchestrator import RecoveryOrchestrator
from tsd_shdt.replay_engine import ReplayEngine
from tsd_shdt.storage import OperationalStore
from tsd_shdt.trust_engine import TrustEngine


def mk_ev(dev: str, seq: int, ts: float, deps=None, eid: str = "", temp: float = 45.0, rt: float = 15.0, err: bool = False) -> TelemetryEvent:
    payload = {"temperature": temp, "vibration": 1.2, "pressure": 101.3}
    return TelemetryEvent(
        event_id=eid or f"id_{dev}_{seq}",
        device_id=dev,
        sequence_no=seq,
        event_timestamp=ts,
        ingest_timestamp=ts,
        schema_version="1.0",
        payload=payload,
        payload_hash=canonical_payload_hash(payload),
        depends_on=deps or [],
        response_time_ms=rt,
        error_flag=err,
        network_stability=0.98,
    )


class TestRecoveryAndReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="tsd_test_")
        self.store = OperationalStore(str(Path(self.tmp) / "ops.db"))
        self.ckpt = CheckpointManager(str(Path(self.tmp) / "ckpts"), self.store, interval_seconds=10.0)
        self.trust = TrustEngine(TrustConfig())
        self.replay = ReplayEngine(self.store, self.trust, retention_seconds=60.0)
        self.worker = DTWorkerCore("worker-test")
        self.driver = InProcessWorkerDriver(self.worker)
        self.healer = ContainerHealer(self.driver)
        self.orch = RecoveryOrchestrator(
            self.store, self.ckpt, self.replay, self.trust, self.healer, BaselineMode.A5_FULL_TSD_SHDT
        )

    def tearDown(self) -> None:
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_durable_persistence_while_worker_stopped_and_recovery(self) -> None:
        # Apply initial events & capture checkpoint
        for seq in (1, 2):
            ev = mk_ev("dev-A", seq, 1000.0 + seq)
            self.store.persist_event(ev)
            self.worker.apply_event(ev)
            self.store.update_event_status(ev.event_id, "APPLIED")

        c1 = self.ckpt.capture(
            self.worker.export_state(),
            dict(self.worker.device_offsets),
            dict(self.worker.last_event_ids),
            list(self.worker.applied_event_ids),
            now_ts=1002.0,
        )
        self.assertTrue(c1.valid)

        # Stop worker; ingress keeps persisting events 3, 4, 5
        self.worker.simulate_crash()
        self.assertFalse(self.worker.alive)
        for seq in (3, 4, 5):
            ev = mk_ev("dev-A", seq, 1002.0 + seq)
            ins, _ = self.store.persist_event(ev)
            self.assertTrue(ins)
        self.assertEqual(self.store.get_backlog_count(), 3)

        # Recover via orchestrator
        res = self.orch.execute_recovery(
            trigger="WORKER_CRASH",
            failure_onset_ts=1002.5,
            detection_ts=1003.0,
            worker_apply_fn=self.worker.apply_event,
            worker_restore_fn=self.worker.restore_from_checkpoint,
            worker_verify_fn=self.worker.verify_invariants,
            worker_degrade_fn=self.worker.evaluate_degradation_from_load,
            now_ts=1006.0,
        )
        self.assertEqual(res["final_state"], RecoveryState.RECOVERED.value)
        self.assertEqual(self.worker.device_offsets["dev-A"], 5)
        self.assertEqual(res["replay_stats"]["replayed"], 3)
        self.assertEqual(res["replay_stats"]["replay_success_rate"], 1.0)

    def test_checkpoint_corruption_falls_back_to_prior_checkpoint(self) -> None:
        ev1 = mk_ev("dev-B", 1, 1000.0)
        self.store.persist_event(ev1)
        self.worker.apply_event(ev1)
        c1 = self.ckpt.capture(
            self.worker.export_state(),
            dict(self.worker.device_offsets),
            dict(self.worker.last_event_ids),
            list(self.worker.applied_event_ids),
            now_ts=1001.0,
        )

        ev2 = mk_ev("dev-B", 2, 1002.0)
        self.store.persist_event(ev2)
        self.worker.apply_event(ev2)
        c2 = self.ckpt.capture(
            self.worker.export_state(),
            dict(self.worker.device_offsets),
            dict(self.worker.last_event_ids),
            list(self.worker.applied_event_ids),
            now_ts=1003.0,
        )

        # Corrupt c2 file on disk
        c2_path = Path(self.tmp) / "ckpts" / f"{c2.checkpoint_id}.json"
        c2_path.write_text('{"checksum":"bad","payload":{}}', encoding="utf-8")

        selected, notes, _ = self.ckpt.select_latest_valid()
        self.assertIsNotNone(selected)
        self.assertEqual(selected.checkpoint_id, c1.checkpoint_id)
        self.assertTrue(any("CHECKPOINT_CORRUPTED_FALLBACK" in n for n in notes))

    def test_fifo_and_causal_ordering_and_duplicate_suppression(self) -> None:
        # dev-low has low trust? Wait: if dev-low is trusted enough (>0.4) but lower than dev-high,
        # dev-high depends on dev-low seq 1! Trust priority must NOT let dev-high run before dev-low seq 1.
        for s in range(1, 7):
            self.trust.update(mk_ev("dev-high", s, 900.0 + s))
            self.trust.update(mk_ev("dev-low", s, 900.0 + s, rt=40.0))

        applied_order = []

        def track_apply(ev: TelemetryEvent):
            applied_order.append(ev.event_id)
            return self.worker.apply_event(ev)

        # Persist out-of-order insertion into DB: dev-high seq 1 (depends on dev-low seq 1), dev-low seq 2, dev-low seq 1
        e_low_1 = mk_ev("dev-low", 1, 1001.0)
        e_low_2 = mk_ev("dev-low", 2, 1002.0)
        e_high_1 = mk_ev("dev-high", 1, 1001.5, deps=[e_low_1.event_id])
        e_dup = mk_ev("dev-low", 1, 1003.0, eid=e_low_1.event_id)

        self.store.persist_event(e_high_1)
        self.store.persist_event(e_low_2)
        self.store.persist_event(e_low_1)
        ins_dup, reason = self.store.persist_event(e_dup)
        self.assertFalse(ins_dup)
        self.assertEqual(reason, "DUPLICATE_EVENT_ID")

        stats, _ = self.replay.replay_pending(
            apply_fn=track_apply,
            device_offsets={},
            applied_ids=set(),
            trust_aware=True,
            now_ts=1005.0,
        )
        self.assertEqual(stats.replayed, 3)
        # dev-low seq 1 MUST precede dev-high seq 1 (causal) and dev-low seq 2 (FIFO)
        self.assertLess(applied_order.index(e_low_1.event_id), applied_order.index(e_high_1.event_id))
        self.assertLess(applied_order.index(e_low_1.event_id), applied_order.index(e_low_2.event_id))

    def test_outage_exceeding_replay_retention_marks_expired(self) -> None:
        old_ev = mk_ev("dev-C", 1, 1000.0)
        self.store.persist_event(old_ev)
        # Replay at now_ts = 1200.0 (> 60s retention)
        stats, _ = self.replay.replay_pending(
            apply_fn=self.worker.apply_event,
            device_offsets={},
            applied_ids=set(),
            trust_aware=False,
            now_ts=1200.0,
        )
        self.assertGreaterEqual(stats.expired, 1)
        self.assertGreaterEqual(stats.unrecoverable, 1)
        self.assertEqual(stats.replayed, 0)

    def test_verification_failure_halts_in_failed_state(self) -> None:
        res = self.orch.execute_recovery(
            trigger="TEST_FAIL_VERIFY",
            failure_onset_ts=1000.0,
            detection_ts=1001.0,
            worker_apply_fn=self.worker.apply_event,
            worker_restore_fn=self.worker.restore_from_checkpoint,
            worker_verify_fn=self.worker.verify_invariants,
            worker_degrade_fn=self.worker.evaluate_degradation_from_load,
            force_verify_fail=True,
        )
        self.assertEqual(res["final_state"], RecoveryState.FAILED.value)
        self.assertEqual(self.orch.state, RecoveryState.FAILED)

    def test_quarantine_manual_release_path(self) -> None:
        bad_ev = mk_ev("dev-q", 1, 1000.0, temp=450.0, rt=250.0, err=True)
        self.store.persist_event(bad_ev)
        q_id = self.store.add_quarantine_entry(bad_ev, ["OUT_OF_RANGE_TEMPERATURE"], 0.25)
        released = self.store.review_quarantine_entry(q_id, QuarantineStatus.RELEASED, "Verified sensor recalibrated")
        self.assertIsNotNone(released)
        self.assertEqual(released["status"], "RELEASED")


if __name__ == "__main__":
    unittest.main()
