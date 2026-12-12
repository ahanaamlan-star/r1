"""SQLite WAL operational storage with versioned schema migrations for TSD-SHDT.

NOTE: Hidden ground-truth labels are intentionally NOT stored or queried here.
They live in a separate isolated module/database accessible only to the evaluator.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tsd_shdt.models import (
    AnomalySignal,
    CheckpointRecord,
    QuarantineStatus,
    RecoveryTransition,
    TelemetryEvent,
    TrustEvidence,
)

SCHEMA_VERSION = 1

MIGRATIONS: List[Tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at REAL NOT NULL,
            description TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS devices (
            device_id TEXT PRIMARY KEY,
            last_sequence_no INTEGER NOT NULL DEFAULT 0,
            last_seen REAL NOT NULL,
            trust_score REAL NOT NULL DEFAULT 0.5,
            trust_band TEXT NOT NULL DEFAULT 'MEDIUM',
            quarantined INTEGER NOT NULL DEFAULT 0,
            cold_start INTEGER NOT NULL DEFAULT 1,
            interaction_count INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            device_id TEXT NOT NULL,
            sequence_no INTEGER NOT NULL,
            event_timestamp REAL NOT NULL,
            ingest_timestamp REAL NOT NULL,
            schema_version TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            payload_hash TEXT NOT NULL,
            depends_on_json TEXT NOT NULL DEFAULT '[]',
            deadline_ts REAL,
            priority_hint INTEGER NOT NULL DEFAULT 1,
            is_safety_critical INTEGER NOT NULL DEFAULT 0,
            response_time_ms REAL NOT NULL DEFAULT 15.0,
            error_flag INTEGER NOT NULL DEFAULT 0,
            network_stability REAL NOT NULL DEFAULT 0.98,
            status TEXT NOT NULL DEFAULT 'PERSISTED',
            applied_at REAL,
            UNIQUE(device_id, sequence_no, event_id)
        );
        CREATE INDEX IF NOT EXISTS idx_events_device_seq ON events(device_id, sequence_no);
        CREATE INDEX IF NOT EXISTS idx_events_ingest_ts ON events(ingest_timestamp);
        CREATE INDEX IF NOT EXISTS idx_events_status ON events(status);

        CREATE TABLE IF NOT EXISTS telemetry_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            device_id TEXT NOT NULL,
            event_id TEXT NOT NULL,
            timestamp REAL NOT NULL,
            temperature REAL,
            vibration REAL,
            pressure REAL,
            response_time_ms REAL,
            error_flag INTEGER NOT NULL DEFAULT 0,
            network_stability REAL
        );
        CREATE INDEX IF NOT EXISTS idx_telemetry_ts ON telemetry_history(timestamp);

        CREATE TABLE IF NOT EXISTS trust_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            device_id TEXT NOT NULL,
            timestamp REAL NOT NULL,
            direct_trust REAL NOT NULL,
            indirect_trust REAL,
            indirect_available INTEGER NOT NULL,
            contextual_trust REAL NOT NULL,
            composite_trust REAL NOT NULL,
            trust_band TEXT NOT NULL,
            quarantined INTEGER NOT NULL,
            cold_start INTEGER NOT NULL,
            confidence REAL NOT NULL,
            reason_codes_json TEXT NOT NULL,
            details_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_trust_dev_ts ON trust_snapshots(device_id, timestamp);

        CREATE TABLE IF NOT EXISTS trust_quarantine (
            quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL,
            device_id TEXT NOT NULL,
            sequence_no INTEGER NOT NULL,
            reason_codes_json TEXT NOT NULL,
            trust_score REAL NOT NULL,
            held_at REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'HELD',
            reviewed_at REAL,
            reviewer_note TEXT DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_quarantine_status ON trust_quarantine(status);

        CREATE TABLE IF NOT EXISTS checkpoints (
            checkpoint_id TEXT PRIMARY KEY,
            created_at REAL NOT NULL,
            schema_version TEXT NOT NULL,
            storage_path TEXT NOT NULL,
            checksum TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            capture_duration_ms REAL NOT NULL,
            write_throughput_mbps REAL NOT NULL,
            valid INTEGER NOT NULL DEFAULT 1,
            metadata_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_ckpt_created ON checkpoints(created_at DESC);

        CREATE TABLE IF NOT EXISTS recovery_runs (
            run_id TEXT PRIMARY KEY,
            baseline_mode TEXT NOT NULL,
            trigger TEXT NOT NULL,
            started_at REAL NOT NULL,
            completed_at REAL,
            final_state TEXT NOT NULL,
            checkpoint_id TEXT,
            mttd_s REAL,
            mttr_s REAL,
            rpo_checkpoint_s REAL,
            rpo_effective_s REAL,
            replay_stats_json TEXT NOT NULL DEFAULT '{}',
            summary_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS recovery_transitions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            timestamp REAL NOT NULL,
            from_state TEXT NOT NULL,
            to_state TEXT NOT NULL,
            trigger TEXT NOT NULL,
            decision TEXT NOT NULL,
            outcome TEXT NOT NULL,
            reason_codes_json TEXT NOT NULL,
            details_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_rec_trans_run ON recovery_transitions(run_id, timestamp);

        CREATE TABLE IF NOT EXISTS anomaly_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL NOT NULL,
            detector TEXT NOT NULL,
            is_anomaly INTEGER NOT NULL,
            score REAL NOT NULL,
            threshold REAL NOT NULL,
            cpu_util REAL NOT NULL,
            mem_util REAL NOT NULL,
            rt_deviation REAL NOT NULL,
            error_rate REAL NOT NULL,
            network_stability REAL NOT NULL,
            latency_ms REAL NOT NULL,
            reason_codes_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS injected_scenarios (
            scenario_id TEXT PRIMARY KEY,
            scenario_type TEXT NOT NULL,
            seed INTEGER NOT NULL,
            started_at REAL NOT NULL,
            ended_at REAL,
            params_json TEXT NOT NULL,
            status TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_configs (
            config_id TEXT PRIMARY KEY,
            created_at REAL NOT NULL,
            name TEXT NOT NULL,
            config_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            config_id TEXT NOT NULL,
            baseline_mode TEXT NOT NULL,
            seed INTEGER NOT NULL,
            created_at REAL NOT NULL,
            metrics_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS system_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL NOT NULL,
            level TEXT NOT NULL,
            component TEXT NOT NULL,
            message TEXT NOT NULL,
            context_json TEXT NOT NULL DEFAULT '{}'
        );
        """,
    )
]


class OperationalStore:
    """Thread-safe SQLite operational database for durable ingress, trust, checkpoints, and recovery."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._apply_migrations()

    def _apply_migrations(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at REAL NOT NULL, description TEXT NOT NULL);"
        )
        rows = self._conn.execute("SELECT version FROM schema_migrations;").fetchall()
        applied = {int(r["version"]) for r in rows}
        for version, sql in MIGRATIONS:
            if version not in applied:
                self._conn.executescript(sql)
                self._conn.execute(
                    "INSERT OR REPLACE INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?);",
                    (version, time.time(), f"Initial schema v{version}"),
                )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def log(self, level: str, component: str, message: str, context: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO system_logs (timestamp, level, component, message, context_json) VALUES (?, ?, ?, ?, ?);",
                (time.time(), level, component, message, json.dumps(context or {})),
            )
            self._conn.commit()

    def get_logs(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM system_logs ORDER BY id DESC LIMIT ?;", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- Events & Durable Ingress ----

    def persist_event(self, event: TelemetryEvent) -> Tuple[bool, str]:
        """Persist event durably before acknowledging. Returns (inserted, reason)."""
        with self._lock:
            existing = self._conn.execute(
                "SELECT event_id FROM events WHERE event_id = ?;", (event.event_id,)
            ).fetchone()
            if existing is not None:
                return False, "DUPLICATE_EVENT_ID"
            self._conn.execute(
                """
                INSERT INTO events (
                    event_id, device_id, sequence_no, event_timestamp, ingest_timestamp,
                    schema_version, payload_json, payload_hash, depends_on_json,
                    deadline_ts, priority_hint, is_safety_critical,
                    response_time_ms, error_flag, network_stability, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event.event_id,
                    event.device_id,
                    event.sequence_no,
                    event.event_timestamp,
                    event.ingest_timestamp,
                    event.schema_version,
                    json.dumps(event.payload, sort_keys=True),
                    event.payload_hash,
                    json.dumps(event.depends_on),
                    event.deadline_ts,
                    event.priority_hint,
                    1 if event.is_safety_critical else 0,
                    event.response_time_ms,
                    1 if event.error_flag else 0,
                    event.network_stability,
                    event.status,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO telemetry_history (
                    device_id, event_id, timestamp, temperature, vibration, pressure,
                    response_time_ms, error_flag, network_stability
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event.device_id,
                    event.event_id,
                    event.event_timestamp,
                    event.payload.get("temperature"),
                    event.payload.get("vibration"),
                    event.payload.get("pressure"),
                    event.response_time_ms,
                    1 if event.error_flag else 0,
                    event.network_stability,
                ),
            )
            self._conn.commit()
            return True, "PERSISTED"

    def update_event_status(self, event_id: str, status: str, applied_at: Optional[float] = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE events SET status = ?, applied_at = COALESCE(?, applied_at) WHERE event_id = ?;",
                (status, applied_at, event_id),
            )
            self._conn.commit()

    def get_events_after(
        self,
        device_offsets: Dict[str, int],
        min_ingest_ts: Optional[float] = None,
        statuses: Optional[List[str]] = None,
        limit: int = 10000,
    ) -> List[TelemetryEvent]:
        with self._lock:
            query = "SELECT * FROM events WHERE 1=1"
            params: List[Any] = []
            if min_ingest_ts is not None:
                query += " AND ingest_timestamp >= ?"
                params.append(min_ingest_ts)
            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                query += f" AND status IN ({placeholders})"
                params.extend(statuses)
            query += " ORDER BY device_id ASC, sequence_no ASC, ingest_timestamp ASC LIMIT ?;"
            params.append(limit)
            rows = self._conn.execute(query, params).fetchall()
        events: List[TelemetryEvent] = []
        for r in rows:
            dev = str(r["device_id"])
            seq = int(r["sequence_no"])
            if seq <= device_offsets.get(dev, 0):
                # Skip already-checkpointed sequences unless pending
                if r["status"] in ("APPLIED", "QUARANTINED", "REJECTED", "EXPIRED", "CORRUPTED"):
                    continue
            events.append(self._row_to_event(r))
        return events

    def get_recent_events(self, limit: int = 100) -> List[TelemetryEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events ORDER BY ingest_timestamp DESC LIMIT ?;", (limit,)
            ).fetchall()
            return [self._row_to_event(r) for r in rows]

    def get_backlog_count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM events WHERE status IN ('PERSISTED', 'PENDING_REPLAY');"
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def get_event_counts_by_status(self) -> Dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM events GROUP BY status;"
            ).fetchall()
            return {str(r["status"]): int(r["cnt"]) for r in rows}

    def expire_events_before(self, cutoff_ts: float) -> int:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE events SET status = 'EXPIRED' WHERE status IN ('PERSISTED', 'PENDING_REPLAY') AND ingest_timestamp < ?;",
                (cutoff_ts,),
            )
            self._conn.commit()
            return int(cur.rowcount)

    @staticmethod
    def _row_to_event(r: sqlite3.Row) -> TelemetryEvent:
        return TelemetryEvent(
            event_id=str(r["event_id"]),
            device_id=str(r["device_id"]),
            sequence_no=int(r["sequence_no"]),
            event_timestamp=float(r["event_timestamp"]),
            ingest_timestamp=float(r["ingest_timestamp"]),
            schema_version=str(r["schema_version"]),
            payload=json.loads(r["payload_json"]),
            payload_hash=str(r["payload_hash"]),
            depends_on=json.loads(r["depends_on_json"]),
            deadline_ts=float(r["deadline_ts"]) if r["deadline_ts"] is not None else None,
            priority_hint=int(r["priority_hint"]),
            is_safety_critical=bool(r["is_safety_critical"]),
            response_time_ms=float(r["response_time_ms"]),
            error_flag=bool(r["error_flag"]),
            network_stability=float(r["network_stability"]),
            status=str(r["status"]),
        )

    # ---- Devices & Trust ----

    def upsert_device_trust(self, ev: TrustEvidence, last_sequence_no: int = 0) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO devices (
                    device_id, last_sequence_no, last_seen, trust_score, trust_band,
                    quarantined, cold_start, interaction_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    last_sequence_no = MAX(devices.last_sequence_no, excluded.last_sequence_no),
                    last_seen = excluded.last_seen,
                    trust_score = excluded.trust_score,
                    trust_band = excluded.trust_band,
                    quarantined = excluded.quarantined,
                    cold_start = excluded.cold_start,
                    interaction_count = excluded.interaction_count;
                """,
                (
                    ev.device_id,
                    last_sequence_no,
                    ev.timestamp,
                    ev.composite_trust,
                    ev.trust_band.value,
                    1 if ev.quarantined else 0,
                    1 if ev.cold_start else 0,
                    ev.interaction_count,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO trust_snapshots (
                    device_id, timestamp, direct_trust, indirect_trust, indirect_available,
                    contextual_trust, composite_trust, trust_band, quarantined, cold_start,
                    confidence, reason_codes_json, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    ev.device_id,
                    ev.timestamp,
                    ev.direct_trust,
                    ev.indirect_trust,
                    1 if ev.indirect_available else 0,
                    ev.contextual_trust,
                    ev.composite_trust,
                    ev.trust_band.value,
                    1 if ev.quarantined else 0,
                    1 if ev.cold_start else 0,
                    ev.confidence,
                    json.dumps(ev.reason_codes),
                    json.dumps(
                        {
                            "effective_weights": ev.effective_weights,
                            "recommender_shares": ev.recommender_shares,
                            "recommender_count": ev.recommender_count,
                            "details": ev.details,
                        }
                    ),
                ),
            )
            self._conn.commit()

    def get_devices(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM devices ORDER BY device_id ASC;").fetchall()
            return [dict(r) for r in rows]

    def get_trust_history(self, device_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            if device_id:
                rows = self._conn.execute(
                    "SELECT * FROM trust_snapshots WHERE device_id = ? ORDER BY id DESC LIMIT ?;",
                    (device_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM trust_snapshots ORDER BY id DESC LIMIT ?;", (limit,)
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["reason_codes"] = json.loads(d.pop("reason_codes_json"))
                d["details"] = json.loads(d.pop("details_json"))
                out.append(d)
            return out

    # ---- Quarantine ----

    def add_quarantine_entry(
        self, event: TelemetryEvent, reason_codes: List[str], trust_score: float
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO trust_quarantine (
                    event_id, device_id, sequence_no, reason_codes_json, trust_score, held_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, 'HELD');
                """,
                (
                    event.event_id,
                    event.device_id,
                    event.sequence_no,
                    json.dumps(reason_codes),
                    trust_score,
                    time.time(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_quarantine_entries(self, status: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM trust_quarantine WHERE status = ? ORDER BY quarantine_id DESC LIMIT ?;",
                    (status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM trust_quarantine ORDER BY quarantine_id DESC LIMIT ?;",
                    (limit,),
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["reason_codes"] = json.loads(d.pop("reason_codes_json"))
                out.append(d)
            return out

    def review_quarantine_entry(self, quarantine_id: int, new_status: QuarantineStatus, note: str = "") -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM trust_quarantine WHERE quarantine_id = ?;", (quarantine_id,)
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                "UPDATE trust_quarantine SET status = ?, reviewed_at = ?, reviewer_note = ? WHERE quarantine_id = ?;",
                (new_status.value, time.time(), note, quarantine_id),
            )
            if new_status == QuarantineStatus.RELEASED:
                self._conn.execute(
                    "UPDATE events SET status = 'PERSISTED' WHERE event_id = ?;",
                    (row["event_id"],),
                )
            elif new_status == QuarantineStatus.REJECTED:
                self._conn.execute(
                    "UPDATE events SET status = 'REJECTED' WHERE event_id = ?;",
                    (row["event_id"],),
                )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM trust_quarantine WHERE quarantine_id = ?;", (quarantine_id,)
            ).fetchone()
            d = dict(updated)
            d["reason_codes"] = json.loads(d.pop("reason_codes_json"))
            return d

    # ---- Checkpoints ----

    def save_checkpoint_meta(self, record: CheckpointRecord, storage_path: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints (
                    checkpoint_id, created_at, schema_version, storage_path, checksum,
                    size_bytes, capture_duration_ms, write_throughput_mbps, valid, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.checkpoint_id,
                    record.created_at,
                    record.schema_version,
                    storage_path,
                    record.checksum,
                    record.size_bytes,
                    record.capture_duration_ms,
                    record.write_throughput_mbps,
                    1 if record.valid else 0,
                    json.dumps(record.metadata),
                ),
            )
            self._conn.commit()

    def list_checkpoints(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM checkpoints ORDER BY created_at DESC LIMIT ?;", (limit,)
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["metadata"] = json.loads(d.pop("metadata_json"))
                out.append(d)
            return out

    def mark_checkpoint_invalid(self, checkpoint_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE checkpoints SET valid = 0 WHERE checkpoint_id = ?;", (checkpoint_id,)
            )
            self._conn.commit()

    # ---- Recovery Runs & Transitions ----

    def record_recovery_run(
        self,
        run_id: str,
        baseline_mode: str,
        trigger: str,
        started_at: float,
        final_state: str,
        completed_at: Optional[float] = None,
        checkpoint_id: Optional[str] = None,
        mttd_s: Optional[float] = None,
        mttr_s: Optional[float] = None,
        rpo_checkpoint_s: Optional[float] = None,
        rpo_effective_s: Optional[float] = None,
        replay_stats: Optional[Dict[str, Any]] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO recovery_runs (
                    run_id, baseline_mode, trigger, started_at, completed_at, final_state,
                    checkpoint_id, mttd_s, mttr_s, rpo_checkpoint_s, rpo_effective_s,
                    replay_stats_json, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    baseline_mode,
                    trigger,
                    started_at,
                    completed_at,
                    final_state,
                    checkpoint_id,
                    mttd_s,
                    mttr_s,
                    rpo_checkpoint_s,
                    rpo_effective_s,
                    json.dumps(replay_stats or {}),
                    json.dumps(summary or {}),
                ),
            )
            self._conn.commit()

    def add_recovery_transition(self, tr: RecoveryTransition) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO recovery_transitions (
                    run_id, timestamp, from_state, to_state, trigger, decision, outcome,
                    reason_codes_json, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    tr.run_id,
                    tr.timestamp,
                    tr.from_state,
                    tr.to_state,
                    tr.trigger,
                    tr.decision,
                    tr.outcome,
                    json.dumps(tr.reason_codes),
                    json.dumps(tr.details),
                ),
            )
            self._conn.commit()

    def get_recovery_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM recovery_runs ORDER BY started_at DESC LIMIT ?;", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["replay_stats"] = json.loads(d.pop("replay_stats_json"))
                d["summary"] = json.loads(d.pop("summary_json"))
                out.append(d)
            return out

    def get_recovery_transitions(self, run_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            if run_id:
                rows = self._conn.execute(
                    "SELECT * FROM recovery_transitions WHERE run_id = ? ORDER BY id ASC LIMIT ?;",
                    (run_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM recovery_transitions ORDER BY id DESC LIMIT ?;", (limit,)
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["reason_codes"] = json.loads(d.pop("reason_codes_json"))
                d["details"] = json.loads(d.pop("details_json"))
                out.append(d)
            return out

    # ---- Anomaly Alerts ----

    def record_anomaly_alert(self, sig: AnomalySignal) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO anomaly_alerts (
                    timestamp, detector, is_anomaly, score, threshold,
                    cpu_util, mem_util, rt_deviation, error_rate, network_stability,
                    latency_ms, reason_codes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    sig.timestamp,
                    sig.detector,
                    1 if sig.is_anomaly else 0,
                    sig.score,
                    sig.threshold,
                    sig.cpu_util,
                    sig.mem_util,
                    sig.rt_deviation,
                    sig.error_rate,
                    sig.network_stability,
                    sig.latency_ms,
                    json.dumps(sig.reason_codes),
                ),
            )
            self._conn.commit()

    def get_anomaly_alerts(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM anomaly_alerts ORDER BY id DESC LIMIT ?;", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["reason_codes"] = json.loads(d.pop("reason_codes_json"))
                out.append(d)
            return out

    # ---- Scenarios & Experiments ----

    def record_scenario(
        self, scenario_id: str, scenario_type: str, seed: int, params: Dict[str, Any], status: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO injected_scenarios (
                    scenario_id, scenario_type, seed, started_at, params_json, status
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (scenario_id, scenario_type, seed, time.time(), json.dumps(params), status),
            )
            self._conn.commit()

    def get_scenarios(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM injected_scenarios ORDER BY started_at DESC LIMIT ?;", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["params"] = json.loads(d.pop("params_json"))
                out.append(d)
            return out

    def save_experiment_config(self, config_id: str, name: str, config: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO experiment_configs (config_id, created_at, name, config_json) VALUES (?, ?, ?, ?);",
                (config_id, time.time(), name, json.dumps(config)),
            )
            self._conn.commit()

    def save_experiment_run(self, config_id: str, baseline_mode: str, seed: int, metrics: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO experiment_runs (config_id, baseline_mode, seed, created_at, metrics_json) VALUES (?, ?, ?, ?, ?);",
                (config_id, baseline_mode, seed, time.time(), json.dumps(metrics)),
            )
            self._conn.commit()

    def get_experiment_runs(self, config_id: Optional[str] = None, limit: int = 500) -> List[Dict[str, Any]]:
        with self._lock:
            if config_id:
                rows = self._conn.execute(
                    "SELECT * FROM experiment_runs WHERE config_id = ? ORDER BY id DESC LIMIT ?;",
                    (config_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM experiment_runs ORDER BY id DESC LIMIT ?;", (limit,)
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["metrics"] = json.loads(d.pop("metrics_json"))
                out.append(d)
            return out
