"""Core domain models, enums, and configuration schemas for TSD-SHDT."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class RecoveryState(str, Enum):
    NORMAL = "NORMAL"
    SUSPECTED = "SUSPECTED"
    ISOLATING = "ISOLATING"
    CHECKPOINT_SELECT = "CHECKPOINT_SELECT"
    RESTORING = "RESTORING"
    REPLAYING = "REPLAYING"
    VERIFYING = "VERIFYING"
    DEGRADED = "DEGRADED"
    RECOVERED = "RECOVERED"
    FAILED = "FAILED"


class TrustBand(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class DeviceMode(str, Enum):
    NORMAL = "normal"
    NOISY = "noisy"
    INTERMITTENT = "intermittent"
    COMPROMISED = "compromised"
    COLLUDING = "colluding"
    ON_OFF = "on_off"
    BAD_MOUTHING = "bad_mouthing"
    REPLAYING = "replaying"
    DATA_POISONING = "data_poisoning"


class DegradationLevel(int, Enum):
    NORMAL = 0
    REDUCE_SAMPLING = 1
    PAUSE_LOW_PRIORITY = 2
    APPROXIMATE_NON_CRITICAL = 3


class BaselineMode(str, Enum):
    A0_RESTART_ONLY = "A0"
    A1_CHECKPOINT_ONLY = "A1"
    A2_CHECKPOINT_REPLAY = "A2"
    A3_TRUST_AWARE_REPLAY = "A3"
    A4_MICRO_HEALING = "A4"
    A5_FULL_TSD_SHDT = "A5"
    SF_DTM_INSPIRED = "SF_DTM_INSPIRED"


class QuarantineStatus(str, Enum):
    HELD = "HELD"
    RELEASED = "RELEASED"
    REJECTED = "REJECTED"


def canonical_payload_hash(payload: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hash of a telemetry payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class TelemetryEvent:
    event_id: str
    device_id: str
    sequence_no: int
    event_timestamp: float
    ingest_timestamp: float
    schema_version: str
    payload: Dict[str, Any]
    payload_hash: str
    depends_on: List[str] = field(default_factory=list)
    deadline_ts: Optional[float] = None
    priority_hint: int = 1
    is_safety_critical: bool = False
    # Metrics observed at edge/ingress (never includes hidden ground truth)
    response_time_ms: float = 15.0
    error_flag: bool = False
    network_stability: float = 0.98
    status: str = "PERSISTED"

    def verify_hash(self) -> bool:
        return self.payload_hash == canonical_payload_hash(self.payload)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TelemetryEvent":
        return cls(
            event_id=str(data["event_id"]),
            device_id=str(data["device_id"]),
            sequence_no=int(data["sequence_no"]),
            event_timestamp=float(data["event_timestamp"]),
            ingest_timestamp=float(data.get("ingest_timestamp", data["event_timestamp"])),
            schema_version=str(data.get("schema_version", "1.0")),
            payload=dict(data["payload"]),
            payload_hash=str(data.get("payload_hash") or canonical_payload_hash(data["payload"])),
            depends_on=list(data.get("depends_on") or []),
            deadline_ts=float(data["deadline_ts"]) if data.get("deadline_ts") is not None else None,
            priority_hint=int(data.get("priority_hint", 1)),
            is_safety_critical=bool(data.get("is_safety_critical", False)),
            response_time_ms=float(data.get("response_time_ms", 15.0)),
            error_flag=bool(data.get("error_flag", False)),
            network_stability=float(data.get("network_stability", 0.98)),
            status=str(data.get("status", "PERSISTED")),
        )


@dataclass
class PeerRecommendation:
    recommender_id: str
    subject_id: str
    score: float
    timestamp: float


@dataclass
class TrustConfig:
    # Demonstrator default thresholds (clearly flagged as uncalibrated defaults)
    high_threshold: float = 0.70
    low_threshold: float = 0.40
    thresholds_calibrated: bool = False
    calibration_note: str = "Demonstrator defaults (0.70/0.40); requires calibration split before deployment."
    alpha: float = 0.60
    decay_lambda: float = 0.05
    history_window: int = 20
    omega_direct: float = 0.50
    omega_indirect: float = 0.25
    omega_context: float = 0.25
    beta_rt: float = 0.40
    beta_err: float = 0.35
    beta_net: float = 0.25
    gamma_sigmoid: float = 6.0
    theta_context: float = 0.55
    cold_start_prior: float = 0.50
    cold_start_min_interactions: int = 5
    max_recommender_share: float = 0.35
    robust_aggregation: str = "trimmed_mean"  # weighted_mean | trimmed_mean | median
    trim_fraction: float = 0.20
    baseline_rt_ms: float = 20.0
    max_rt_deviation_ms: float = 200.0


@dataclass
class TrustEvidence:
    device_id: str
    timestamp: float
    direct_trust: float
    indirect_trust: Optional[float]
    indirect_available: bool
    contextual_trust: float
    composite_trust: float
    trust_band: TrustBand
    quarantined: bool
    cold_start: bool
    confidence: float
    interaction_count: int
    recommender_count: int
    effective_weights: Dict[str, float]
    recommender_shares: Dict[str, float]
    reason_codes: List[str]
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["trust_band"] = self.trust_band.value
        return d


@dataclass
class AnomalySignal:
    timestamp: float
    detector: str  # "threshold" | "lstm"
    is_anomaly: bool
    score: float
    threshold: float
    cpu_util: float
    mem_util: float
    rt_deviation: float
    error_rate: float
    network_stability: float
    latency_ms: float
    reason_codes: List[str] = field(default_factory=list)


@dataclass
class CheckpointRecord:
    checkpoint_id: str
    created_at: float
    schema_version: str
    dt_state: Dict[str, Any]
    device_offsets: Dict[str, int]
    last_event_ids: Dict[str, str]
    applied_event_ids: List[str]
    metadata: Dict[str, Any]
    checksum: str
    size_bytes: int
    capture_duration_ms: float
    write_throughput_mbps: float
    valid: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RecoveryTransition:
    run_id: str
    timestamp: float
    from_state: str
    to_state: str
    trigger: str
    decision: str
    outcome: str
    reason_codes: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReplayStats:
    generated: int = 0
    persisted: int = 0
    eligible: int = 0
    replayed: int = 0
    duplicate_suppressed: int = 0
    skipped: int = 0
    expired: int = 0
    corrupted: int = 0
    quarantined: int = 0
    out_of_order_or_gap: int = 0
    unrecoverable: int = 0
    replay_duration_ms: float = 0.0
    replay_throughput_eps: float = 0.0
    ordering_policy: str = "per-device FIFO + causal DAG + trust/deadline/age priority among ready streams"

    @property
    def replay_success_rate(self) -> Optional[float]:
        if self.eligible <= 0:
            return None
        return self.replayed / float(self.eligible)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["replay_success_rate"] = self.replay_success_rate
        return d


@dataclass
class HiddenGroundTruthLabel:
    """Strictly isolated from trust_engine; accessible ONLY by evaluator."""

    device_id: str
    window_start: float
    window_end: float
    is_malicious: bool
    attack_type: str
    notes: str = ""
