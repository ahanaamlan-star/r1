"""Explicit state-machine recovery orchestrator for TSD-SHDT.

States:
  NORMAL -> SUSPECTED -> ISOLATING -> CHECKPOINT_SELECT -> RESTORING ->
  REPLAYING -> VERIFYING -> (DEGRADED | RECOVERED | FAILED)

Supports all baseline/ablation configurations (A0..A5, SF_DTM_INSPIRED) so
baselines and ablations execute through identical interfaces and workloads.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from tsd_shdt.checkpoint_manager import CheckpointManager
from tsd_shdt.container_healer import ContainerHealer
from tsd_shdt.dt_worker_core import DTWorkerCore
from tsd_shdt.models import (
    BaselineMode,
    CheckpointRecord,
    DegradationLevel,
    RecoveryState,
    RecoveryTransition,
    ReplayStats,
    TelemetryEvent,
)
from tsd_shdt.replay_engine import ReplayEngine
from tsd_shdt.storage import OperationalStore
from tsd_shdt.trust_engine import TrustEngine


class RecoveryOrchestrator:
    """Coordinates detection, isolation, checkpoint rollback, replay, healing, and verification."""

    def __init__(
        self,
        store: OperationalStore,
        checkpoint_manager: CheckpointManager,
        replay_engine: ReplayEngine,
        trust_engine: TrustEngine,
        healer: ContainerHealer,
        baseline_mode: BaselineMode = BaselineMode.A5_FULL_TSD_SHDT,
    ) -> None:
        self.store = store
        self.ckpt_mgr = checkpoint_manager
        self.replay_engine = replay_engine
        self.trust_engine = trust_engine
        self.healer = healer
        self.baseline_mode = baseline_mode
        self.state: RecoveryState = RecoveryState.NORMAL
        self.current_run_id: Optional[str] = None
        self.last_recovery_summary: Dict[str, Any] = {}

    def _transition(
        self,
        run_id: str,
        to_state: RecoveryState,
        trigger: str,
        decision: str,
        outcome: str,
        reason_codes: Optional[List[str]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        tr = RecoveryTransition(
            run_id=run_id,
            timestamp=time.time(),
            from_state=self.state.value,
            to_state=to_state.value,
            trigger=trigger,
            decision=decision,
            outcome=outcome,
            reason_codes=reason_codes or [],
            details=details or {},
        )
        self.store.add_recovery_transition(tr)
        self.state = to_state

    def execute_recovery(
        self,
        trigger: str,
        failure_onset_ts: float,
        detection_ts: float,
        worker_apply_fn: Callable[[TelemetryEvent], Tuple[bool, str]],
        worker_restore_fn: Callable[[CheckpointRecord], None],
        worker_verify_fn: Callable[[], Tuple[bool, List[str]]],
        worker_degrade_fn: Callable[[float], DegradationLevel],
        sys_util: float = 0.35,
        generated_count: Optional[int] = None,
        now_ts: Optional[float] = None,
        force_verify_fail: bool = False,
    ) -> Dict[str, Any]:
        """Run the full recovery state machine according to `self.baseline_mode`."""
        run_id = f"rec_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        self.current_run_id = run_id
        t_start = time.perf_counter()
        now = now_ts if now_ts is not None else time.time()

        mttd_s = max(0.0, detection_ts - failure_onset_ts)
        mode = self.baseline_mode

        use_checkpoint = mode in (
            BaselineMode.A1_CHECKPOINT_ONLY,
            BaselineMode.A2_CHECKPOINT_REPLAY,
            BaselineMode.A3_TRUST_AWARE_REPLAY,
            BaselineMode.A4_MICRO_HEALING,
            BaselineMode.A5_FULL_TSD_SHDT,
        )
        use_replay = mode in (
            BaselineMode.A2_CHECKPOINT_REPLAY,
            BaselineMode.A3_TRUST_AWARE_REPLAY,
            BaselineMode.A4_MICRO_HEALING,
            BaselineMode.A5_FULL_TSD_SHDT,
        )
        use_trust = mode in (
            BaselineMode.A3_TRUST_AWARE_REPLAY,
            BaselineMode.A4_MICRO_HEALING,
            BaselineMode.A5_FULL_TSD_SHDT,
        )
        use_micro_healing = mode in (
            BaselineMode.A4_MICRO_HEALING,
            BaselineMode.A5_FULL_TSD_SHDT,
        )
        use_degradation = mode == BaselineMode.A5_FULL_TSD_SHDT

        # 1. SUSPECTED
        self._transition(
            run_id,
            RecoveryState.SUSPECTED,
            trigger=trigger,
            decision=f"Detect anomaly/failure under baseline {mode.value}",
            outcome="ANOMALY_CONFIRMED",
            reason_codes=[trigger],
            details={"mttd_s": round(mttd_s, 6)},
        )

        # 2. ISOLATING
        self.healer.isolate_traffic()
        self._transition(
            run_id,
            RecoveryState.ISOLATING,
            trigger=trigger,
            decision="Mark worker unavailable and pause direct routing while preserving durable ingress",
            outcome="INGRESS_PRESERVED_WORKER_ISOLATED",
        )

        # 3. Heal / Restart worker container (micro-healing vs full VM/cold restart baseline)
        if use_micro_healing:
            healed, heal_msg, heal_details = self.healer.heal_worker()
        else:
            # A0/A1/A2/A3/SF_DTM_INSPIRED: restart driver directly (simulates cold/VM restart overhead in experiments)
            ok, msg = self.healer.driver.restart_worker()
            healed = ok
            heal_msg = f"BASELINE_RESTART:{msg}"
            heal_details = {"baseline": mode.value}

        if not healed:
            self._transition(
                run_id,
                RecoveryState.FAILED,
                trigger="HEALER_FAILED",
                decision="Abort automatic promotion; escalate to operator",
                outcome=heal_msg,
                reason_codes=[heal_msg],
                details=heal_details,
            )
            mttr_s = max(0.0, (time.perf_counter() - t_start) + mttd_s)
            self.store.record_recovery_run(
                run_id=run_id,
                baseline_mode=mode.value,
                trigger=trigger,
                started_at=failure_onset_ts,
                completed_at=time.time(),
                final_state=RecoveryState.FAILED.value,
                mttd_s=mttd_s,
                mttr_s=mttr_s,
                summary={"error": heal_msg, **heal_details},
            )
            return {"run_id": run_id, "final_state": RecoveryState.FAILED.value, "error": heal_msg}

        # 4. CHECKPOINT_SELECT & RESTORING
        selected_ckpt: Optional[CheckpointRecord] = None
        device_offsets: Dict[str, int] = {}
        applied_ids: Set[str] = set()
        rpo_checkpoint_s: Optional[float] = None
        restore_notes: List[str] = []

        if use_checkpoint:
            self._transition(
                run_id,
                RecoveryState.CHECKPOINT_SELECT,
                trigger="WORKER_READY_FOR_RESTORE",
                decision="Select latest checksum-valid external checkpoint",
                outcome="SEARCHING_CHECKPOINT_STORE",
            )
            selected_ckpt, restore_notes, restore_ms = self.ckpt_mgr.select_latest_valid()
            if selected_ckpt is not None:
                rpo_checkpoint_s = max(0.0, failure_onset_ts - selected_ckpt.created_at)
                self._transition(
                    run_id,
                    RecoveryState.RESTORING,
                    trigger="CHECKPOINT_VALIDATED",
                    decision=f"Restore checkpoint {selected_ckpt.checkpoint_id}",
                    outcome="RESTORING_STATE_AND_OFFSETS",
                    reason_codes=restore_notes,
                    details={"restore_ms": restore_ms, "checksum": selected_ckpt.checksum},
                )
                worker_restore_fn(selected_ckpt)
                device_offsets = dict(selected_ckpt.device_offsets)
                applied_ids = set(selected_ckpt.applied_event_ids)
            else:
                restore_notes.append("COLD_START_NO_CHECKPOINT")
                self._transition(
                    run_id,
                    RecoveryState.RESTORING,
                    trigger="NO_VALID_CHECKPOINT",
                    decision="Proceed with cold offsets (0) for replay",
                    outcome="COLD_OFFSET_FALLBACK",
                    reason_codes=restore_notes,
                )

        # 5. REPLAYING
        replay_stats = ReplayStats()
        replay_audit: List[Dict[str, str]] = []
        if use_replay:
            self._transition(
                run_id,
                RecoveryState.REPLAYING,
                trigger="STATE_RESTORED",
                decision=(
                    "Replay durable events preserving per-device FIFO & causal dependencies"
                    + (" with trust admission/priority" if use_trust else " without trust prioritization")
                ),
                outcome="REPLAY_STARTED",
            )
            replay_stats, replay_audit = self.replay_engine.replay_pending(
                apply_fn=worker_apply_fn,
                device_offsets=device_offsets,
                applied_ids=applied_ids,
                trust_aware=use_trust,
                now_ts=now,
                generated_count_override=generated_count,
            )

        # 6. VERIFYING
        self._transition(
            run_id,
            RecoveryState.VERIFYING,
            trigger="REPLAY_COMPLETED" if use_replay else "RESTORE_COMPLETED",
            decision="Verify worker readiness, state invariants, checkpoint integrity, and offsets",
            outcome="RUNNING_VERIFICATION",
        )
        inv_ok, inv_issues = worker_verify_fn()
        ready_ok, ready_info = self.healer.driver.is_ready()

        if force_verify_fail:
            inv_ok = False
            inv_issues.append("FORCED_VERIFICATION_FAILURE_TEST")

        if not inv_ok or not ready_ok:
            reasons = inv_issues + ([] if ready_ok else ["WORKER_NOT_READY"])
            self._transition(
                run_id,
                RecoveryState.FAILED,
                trigger="VERIFICATION_FAILED",
                decision="Halt promotion to RECOVERED; mark FAILED / NEEDS_REVIEW",
                outcome="VERIFICATION_REJECTED",
                reason_codes=reasons,
                details={"ready_info": ready_info},
            )
            mttr_s = max(0.0, (time.perf_counter() - t_start) + mttd_s)
            self.store.record_recovery_run(
                run_id=run_id,
                baseline_mode=mode.value,
                trigger=trigger,
                started_at=failure_onset_ts,
                completed_at=time.time(),
                final_state=RecoveryState.FAILED.value,
                checkpoint_id=selected_ckpt.checkpoint_id if selected_ckpt else None,
                mttd_s=mttd_s,
                mttr_s=mttr_s,
                rpo_checkpoint_s=rpo_checkpoint_s,
                replay_stats=replay_stats.to_dict(),
                summary={"verification_issues": reasons},
            )
            return {
                "run_id": run_id,
                "final_state": RecoveryState.FAILED.value,
                "issues": reasons,
                "replay_stats": replay_stats.to_dict(),
            }

        # 7. Check graceful degradation vs RECOVERED
        deg_level = DegradationLevel.NORMAL
        if use_degradation:
            deg_level = worker_degrade_fn(sys_util)

        self.healer.resume_traffic()
        self.healer.reset_counters()

        final_state = (
            RecoveryState.DEGRADED
            if deg_level != DegradationLevel.NORMAL
            else RecoveryState.RECOVERED
        )
        self._transition(
            run_id,
            final_state,
            trigger="VERIFICATION_PASSED",
            decision=(
                f"Promote to {final_state.value} (degradation_level={deg_level.value})"
            ),
            outcome="SERVICE_RESTORED",
            reason_codes=restore_notes + [f"DEGRADATION_L{deg_level.value}"],
        )

        # Effective RPO: if replay succeeded for buffered events, data loss is only unrecoverable events
        rpo_effective_s = (
            0.0
            if (use_replay and replay_stats.unrecoverable == 0)
            else rpo_checkpoint_s
        )
        mttr_s = max(0.0, (time.perf_counter() - t_start) + mttd_s)

        summary = {
            "run_id": run_id,
            "baseline_mode": mode.value,
            "final_state": final_state.value,
            "checkpoint_id": selected_ckpt.checkpoint_id if selected_ckpt else None,
            "degradation_level": deg_level.value,
            "mttd_s": round(mttd_s, 6),
            "mttr_s": round(mttr_s, 6),
            "rpo_checkpoint_s": round(rpo_checkpoint_s, 4) if rpo_checkpoint_s is not None else None,
            "rpo_effective_s": round(rpo_effective_s, 4) if rpo_effective_s is not None else None,
            "replay_stats": replay_stats.to_dict(),
            "restore_notes": restore_notes,
            "heal_details": heal_details,
            "audit_count": len(replay_audit),
        }
        self.store.record_recovery_run(
            run_id=run_id,
            baseline_mode=mode.value,
            trigger=trigger,
            started_at=failure_onset_ts,
            completed_at=time.time(),
            final_state=final_state.value,
            checkpoint_id=selected_ckpt.checkpoint_id if selected_ckpt else None,
            mttd_s=mttd_s,
            mttr_s=mttr_s,
            rpo_checkpoint_s=rpo_checkpoint_s,
            rpo_effective_s=rpo_effective_s,
            replay_stats=replay_stats.to_dict(),
            summary=summary,
        )
        self.last_recovery_summary = summary
        # Return to NORMAL after logging RECOVERED if no active degradation
        if final_state == RecoveryState.RECOVERED:
            self.state = RecoveryState.NORMAL
        return summary
