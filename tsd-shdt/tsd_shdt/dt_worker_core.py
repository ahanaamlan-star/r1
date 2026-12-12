"""Stateful Digital Twin worker simulation core for TSD-SHDT.

Maintains virtual asset state, per-device consumed offsets, idempotency keys,
invariant verification, and 4-level graceful degradation without silently degrading
safety-critical control updates.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from tsd_shdt.models import CheckpointRecord, DegradationLevel, TelemetryEvent


class DTWorkerCore:
    """In-memory stateful Digital Twin asset model."""

    def __init__(self, worker_id: str = "dt-worker-1") -> None:
        self.worker_id = worker_id
        self.ready: bool = True
        self.alive: bool = True
        self.degradation_level: DegradationLevel = DegradationLevel.NORMAL
        self.cpu_util: float = 0.22
        self.mem_util: float = 0.28
        self.error_rate: float = 0.01
        self.network_stability: float = 0.98
        self.restart_count: int = 0
        self.started_at: float = time.time()

        # Stateful DT asset model
        self.device_states: Dict[str, Dict[str, Any]] = {}
        self.device_offsets: Dict[str, int] = {}
        self.last_event_ids: Dict[str, str] = {}
        self.applied_event_ids: List[str] = []
        self._applied_set: Set[str] = set()

        self.total_applied: int = 0
        self.non_critical_skipped_by_degradation: int = 0
        self.safety_critical_applied: int = 0
        self.asset_health_index: float = 1.0
        self.mean_temperature: float = 42.0
        self.mean_vibration: float = 1.2
        self.analytics_mode: str = "FULL"
        self.state_version: int = 0

    def apply_event(self, event: TelemetryEvent) -> Tuple[bool, str]:
        """Apply one validated, causally ready telemetry event idempotently."""
        if not self.alive or not self.ready:
            return False, "WORKER_UNAVAILABLE"

        if event.event_id in self._applied_set:
            return False, "DUPLICATE_IDEMPOTENT_SKIP"

        expected_seq = self.device_offsets.get(event.device_id, 0) + 1
        if event.sequence_no < expected_seq:
            return False, "STALE_SEQUENCE_DUPLICATE"
        if event.sequence_no > expected_seq:
            return False, f"SEQUENCE_GAP_EXPECTED_{expected_seq}_GOT_{event.sequence_no}"

        # Graceful degradation: NEVER skip or silently degrade safety-critical controls
        if not event.is_safety_critical:
            if self.degradation_level == DegradationLevel.REDUCE_SAMPLING:
                if event.sequence_no % 2 == 0:
                    self._record_offset_only(event)
                    self.non_critical_skipped_by_degradation += 1
                    return True, "APPLIED_LEVEL1_REDUCED_SAMPLING"
            elif self.degradation_level == DegradationLevel.PAUSE_LOW_PRIORITY:
                if event.priority_hint <= 1:
                    self._record_offset_only(event)
                    self.non_critical_skipped_by_degradation += 1
                    return True, "APPLIED_LEVEL2_PAUSED_LOW_PRIORITY"
            elif self.degradation_level == DegradationLevel.APPROXIMATE_NON_CRITICAL:
                # Approximate update with lightweight delta rather than full analytics
                self._apply_lightweight(event)
                return True, "APPLIED_LEVEL3_APPROXIMATED"

        # Full state update (and always full for safety-critical events)
        temp = float(event.payload.get("temperature", 45.0))
        vib = float(event.payload.get("vibration", 1.5))
        pres = float(event.payload.get("pressure", 101.3))

        prev = self.device_states.get(
            event.device_id,
            {
                "temperature_ema": temp,
                "vibration_ema": vib,
                "pressure_ema": pres,
                "update_count": 0,
                "last_timestamp": event.event_timestamp,
            },
        )
        alpha = 0.35
        prev["temperature_ema"] = round(alpha * temp + (1 - alpha) * prev["temperature_ema"], 4)
        prev["vibration_ema"] = round(alpha * vib + (1 - alpha) * prev["vibration_ema"], 4)
        prev["pressure_ema"] = round(alpha * pres + (1 - alpha) * prev["pressure_ema"], 4)
        prev["last_temperature"] = temp
        prev["last_vibration"] = vib
        prev["last_pressure"] = pres
        prev["update_count"] = int(prev["update_count"]) + 1
        prev["last_timestamp"] = event.event_timestamp
        self.device_states[event.device_id] = prev

        self._record_offset_only(event)
        self.total_applied += 1
        if event.is_safety_critical:
            self.safety_critical_applied += 1
        self.state_version += 1
        self._recompute_asset_aggregates()
        return True, "APPLIED"

    def _record_offset_only(self, event: TelemetryEvent) -> None:
        self.device_offsets[event.device_id] = event.sequence_no
        self.last_event_ids[event.device_id] = event.event_id
        self._applied_set.add(event.event_id)
        self.applied_event_ids.append(event.event_id)
        if len(self.applied_event_ids) > 20000:
            dropped = self.applied_event_ids.pop(0)
            self._applied_set.discard(dropped)

    def _apply_lightweight(self, event: TelemetryEvent) -> None:
        temp = float(event.payload.get("temperature", self.mean_temperature))
        vib = float(event.payload.get("vibration", self.mean_vibration))
        prev = self.device_states.setdefault(
            event.device_id,
            {
                "temperature_ema": temp,
                "vibration_ema": vib,
                "pressure_ema": 101.3,
                "update_count": 0,
                "last_timestamp": event.event_timestamp,
            },
        )
        prev["temperature_ema"] = round(0.1 * temp + 0.9 * prev["temperature_ema"], 4)
        prev["vibration_ema"] = round(0.1 * vib + 0.9 * prev["vibration_ema"], 4)
        prev["update_count"] = int(prev["update_count"]) + 1
        prev["last_timestamp"] = event.event_timestamp
        self._record_offset_only(event)
        self.total_applied += 1
        self.state_version += 1
        self._recompute_asset_aggregates()

    def _recompute_asset_aggregates(self) -> None:
        if not self.device_states:
            return
        temps = [float(s["temperature_ema"]) for s in self.device_states.values()]
        vibs = [float(s["vibration_ema"]) for s in self.device_states.values()]
        self.mean_temperature = round(sum(temps) / len(temps), 4)
        self.mean_vibration = round(sum(vibs) / len(vibs), 4)
        # Bounded health index in [0, 1]
        temp_penalty = max(0.0, (self.mean_temperature - 75.0) / 100.0)
        vib_penalty = max(0.0, (self.mean_vibration - 5.0) / 20.0)
        self.asset_health_index = round(max(0.0, min(1.0, 1.0 - temp_penalty - vib_penalty)), 4)

    def set_degradation(self, level: DegradationLevel) -> None:
        self.degradation_level = level
        mapping = {
            DegradationLevel.NORMAL: "FULL",
            DegradationLevel.REDUCE_SAMPLING: "REDUCED_SAMPLING_50PCT",
            DegradationLevel.PAUSE_LOW_PRIORITY: "PAUSED_LOW_PRIORITY",
            DegradationLevel.APPROXIMATE_NON_CRITICAL: "APPROXIMATE_NON_CRITICAL",
        }
        self.analytics_mode = mapping[level]

    def evaluate_degradation_from_load(
        self, u_sys: float, u_threshold: float = 0.75, delta_u: float = 0.08
    ) -> DegradationLevel:
        """Eq. (12): Dlevel = max(0, min(3, floor((u_sys - u_threshold) / delta_u)))."""
        if u_sys <= u_threshold:
            level = DegradationLevel.NORMAL
        else:
            raw = int((u_sys - u_threshold) // max(1e-6, delta_u)) + 1
            level = DegradationLevel(max(0, min(3, raw)))
        self.set_degradation(level)
        return level

    def container_health_score(
        self, rho: Tuple[float, float, float, float] = (0.30, 0.25, 0.25, 0.20)
    ) -> float:
        r1, r2, r3, r4 = rho
        hc = (
            r1 * (1.0 - max(0.0, min(1.0, self.cpu_util)))
            + r2 * (1.0 - max(0.0, min(1.0, self.mem_util)))
            + r3 * (1.0 - max(0.0, min(1.0, self.error_rate)))
            + r4 * max(0.0, min(1.0, self.network_stability))
        )
        return round(max(0.0, min(1.0, hc)), 4)

    def export_state(self) -> Dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "degradation_level": int(self.degradation_level.value),
            "analytics_mode": self.analytics_mode,
            "device_states": self.device_states,
            "total_applied": self.total_applied,
            "safety_critical_applied": self.safety_critical_applied,
            "non_critical_skipped_by_degradation": self.non_critical_skipped_by_degradation,
            "asset_health_index": self.asset_health_index,
            "mean_temperature": self.mean_temperature,
            "mean_vibration": self.mean_vibration,
            "state_version": self.state_version,
        }

    def state_hash(self) -> str:
        raw = json.dumps(self.export_state(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def restore_from_checkpoint(self, ckpt: CheckpointRecord) -> None:
        st = ckpt.dt_state
        self.device_states = {k: dict(v) for k, v in st.get("device_states", {}).items()}
        self.total_applied = int(st.get("total_applied", 0))
        self.safety_critical_applied = int(st.get("safety_critical_applied", 0))
        self.non_critical_skipped_by_degradation = int(
            st.get("non_critical_skipped_by_degradation", 0)
        )
        self.asset_health_index = float(st.get("asset_health_index", 1.0))
        self.mean_temperature = float(st.get("mean_temperature", 42.0))
        self.mean_vibration = float(st.get("mean_vibration", 1.2))
        self.state_version = int(st.get("state_version", 0))
        self.set_degradation(DegradationLevel(int(st.get("degradation_level", 0))))

        self.device_offsets = dict(ckpt.device_offsets)
        self.last_event_ids = dict(ckpt.last_event_ids)
        self.applied_event_ids = list(ckpt.applied_event_ids)
        self._applied_set = set(self.applied_event_ids)

    def reset_state(self) -> None:
        """Full cold reset (simulates restart-only baseline without checkpoint)."""
        self.device_states.clear()
        self.device_offsets.clear()
        self.last_event_ids.clear()
        self.applied_event_ids.clear()
        self._applied_set.clear()
        self.total_applied = 0
        self.safety_critical_applied = 0
        self.non_critical_skipped_by_degradation = 0
        self.asset_health_index = 1.0
        self.mean_temperature = 42.0
        self.mean_vibration = 1.2
        self.state_version = 0
        self.set_degradation(DegradationLevel.NORMAL)

    def verify_invariants(self) -> Tuple[bool, List[str]]:
        """Check DT internal state consistency invariants."""
        issues: List[str] = []
        if not (0.0 <= self.asset_health_index <= 1.0):
            issues.append("INVARIANT_ASSET_HEALTH_OUT_OF_BOUNDS")
        for dev, off in self.device_offsets.items():
            if off < 0:
                issues.append(f"INVARIANT_NEGATIVE_OFFSET:{dev}")
        if self.total_applied < 0 or self.state_version < 0:
            issues.append("INVARIANT_NEGATIVE_COUNTERS")
        for dev, st in self.device_states.items():
            if st.get("temperature_ema") is None or st.get("vibration_ema") is None:
                issues.append(f"INVARIANT_MISSING_FIELDS:{dev}")
        return len(issues) == 0, issues

    def simulate_crash(self) -> None:
        self.alive = False
        self.ready = False

    def restart(self, preserve_memory: bool = False) -> None:
        if not preserve_memory:
            self.reset_state()
        self.alive = True
        self.ready = True
        self.restart_count += 1
        self.cpu_util = 0.22
        self.mem_util = 0.28
        self.error_rate = 0.01
        self.network_stability = 0.98
        self.started_at = time.time()
