"""Checkpoint manager for TSD-SHDT.

Captures versioned, SHA-256 checksummed snapshots external to the DT worker process/container.
Validates checksums and schema versions on restore and falls back to prior valid
checkpoints if the latest checkpoint is corrupted.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tsd_shdt.models import CheckpointRecord
from tsd_shdt.storage import OperationalStore

CHECKPOINT_SCHEMA_VERSION = "1.0"


class CheckpointManager:
    """Writes and validates external versioned DT state checkpoints."""

    def __init__(
        self,
        checkpoint_dir: str,
        store: OperationalStore,
        interval_seconds: float = 30.0,
        schema_version: str = CHECKPOINT_SCHEMA_VERSION,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.store = store
        self.interval_seconds = interval_seconds
        self.schema_version = schema_version
        self.last_checkpoint_ts: float = 0.0
        self.capture_durations_ms: List[float] = []
        self.restore_durations_ms: List[float] = []
        self.sizes_bytes: List[int] = []

    def checkpoint_age(self, now_ts: Optional[float] = None) -> float:
        now = now_ts if now_ts is not None else time.time()
        if self.last_checkpoint_ts <= 0:
            return 0.0
        return max(0.0, now - self.last_checkpoint_ts)

    def should_checkpoint(self, now_ts: Optional[float] = None) -> bool:
        now = now_ts if now_ts is not None else time.time()
        if self.last_checkpoint_ts <= 0:
            return True
        return (now - self.last_checkpoint_ts) >= self.interval_seconds

    @staticmethod
    def compute_checksum(payload_bytes: bytes) -> str:
        return hashlib.sha256(payload_bytes).hexdigest()

    def capture(
        self,
        dt_state: Dict[str, Any],
        device_offsets: Dict[str, int],
        last_event_ids: Dict[str, str],
        applied_event_ids: List[str],
        metadata: Optional[Dict[str, Any]] = None,
        now_ts: Optional[float] = None,
    ) -> CheckpointRecord:
        t0 = time.perf_counter()
        created_at = now_ts if now_ts is not None else time.time()
        ckpt_id = f"ckpt_{int(created_at * 1000)}_{uuid.uuid4().hex[:8]}"

        body = {
            "checkpoint_id": ckpt_id,
            "created_at": created_at,
            "schema_version": self.schema_version,
            "dt_state": dt_state,
            "device_offsets": device_offsets,
            "last_event_ids": last_event_ids,
            # Keep bounded recent idempotency cache plus offsets
            "applied_event_ids": applied_event_ids[-10000:],
            "metadata": metadata or {},
        }
        raw_bytes = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        checksum = self.compute_checksum(raw_bytes)
        envelope = {
            "checksum": checksum,
            "schema_version": self.schema_version,
            "payload": body,
        }
        file_bytes = json.dumps(envelope, indent=2, sort_keys=True).encode("utf-8")
        path = self.checkpoint_dir / f"{ckpt_id}.json"

        tmp_path = self.checkpoint_dir / f".{ckpt_id}.json.tmp"
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

        elapsed_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)
        size_bytes = len(file_bytes)
        throughput_mbps = (size_bytes / (1024.0 * 1024.0)) / (elapsed_ms / 1000.0)

        record = CheckpointRecord(
            checkpoint_id=ckpt_id,
            created_at=created_at,
            schema_version=self.schema_version,
            dt_state=dt_state,
            device_offsets=device_offsets,
            last_event_ids=last_event_ids,
            applied_event_ids=applied_event_ids[-10000:],
            metadata={
                **(metadata or {}),
                "interval_seconds": self.interval_seconds,
                "rpo_note": (
                    f"Checkpoint cadence={self.interval_seconds}s bounds checkpoint-only RPO to "
                    "time since last checkpoint; <2s effective data loss requires external durable ingress replay."
                ),
            },
            checksum=checksum,
            size_bytes=size_bytes,
            capture_duration_ms=round(elapsed_ms, 4),
            write_throughput_mbps=round(throughput_mbps, 4),
            valid=True,
        )
        self.store.save_checkpoint_meta(record, str(path))
        self.last_checkpoint_ts = created_at
        self.capture_durations_ms.append(elapsed_ms)
        self.sizes_bytes.append(size_bytes)
        return record

    def validate_and_load(self, storage_path: str, expected_checksum: str) -> Tuple[Optional[CheckpointRecord], str]:
        p = Path(storage_path)
        if not p.exists():
            return None, "CHECKPOINT_FILE_MISSING"
        try:
            raw = p.read_bytes()
            envelope = json.loads(raw.decode("utf-8"))
            body = envelope["payload"]
            stored_checksum = envelope["checksum"]
            body_bytes = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
            computed = self.compute_checksum(body_bytes)
            if computed != stored_checksum or computed != expected_checksum:
                return None, "CHECKPOINT_CHECKSUM_MISMATCH"
            if str(body.get("schema_version")) != self.schema_version:
                return None, "CHECKPOINT_SCHEMA_MISMATCH"
            record = CheckpointRecord(
                checkpoint_id=str(body["checkpoint_id"]),
                created_at=float(body["created_at"]),
                schema_version=str(body["schema_version"]),
                dt_state=dict(body["dt_state"]),
                device_offsets={str(k): int(v) for k, v in body["device_offsets"].items()},
                last_event_ids={str(k): str(v) for k, v in body["last_event_ids"].items()},
                applied_event_ids=[str(x) for x in body.get("applied_event_ids", [])],
                metadata=dict(body.get("metadata", {})),
                checksum=computed,
                size_bytes=len(raw),
                capture_duration_ms=0.0,
                write_throughput_mbps=0.0,
                valid=True,
            )
            return record, "OK"
        except Exception as exc:
            return None, f"CHECKPOINT_CORRUPT_READ:{type(exc).__name__}"

    def select_latest_valid(self) -> Tuple[Optional[CheckpointRecord], List[str], float]:
        """Select latest valid checkpoint, falling back to earlier checkpoints on corruption."""
        t0 = time.perf_counter()
        notes: List[str] = []
        candidates = self.store.list_checkpoints(limit=50)
        for cand in candidates:
            if not cand.get("valid", 1):
                notes.append(f"SKIPPED_INVALID:{cand['checkpoint_id']}")
                continue
            rec, status = self.validate_and_load(cand["storage_path"], cand["checksum"])
            if rec is not None:
                elapsed_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)
                self.restore_durations_ms.append(elapsed_ms)
                notes.append(f"SELECTED_CHECKPOINT:{rec.checkpoint_id}")
                return rec, notes, round(elapsed_ms, 4)
            # Mark corrupted in DB and fall back to previous
            self.store.mark_checkpoint_invalid(cand["checkpoint_id"])
            notes.append(f"CHECKPOINT_CORRUPTED_FALLBACK:{cand['checkpoint_id']}:{status}")

        elapsed_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)
        return None, notes + ["NO_VALID_CHECKPOINT_FOUND"], round(elapsed_ms, 4)

    def get_overhead_summary(self) -> Dict[str, Any]:
        avg_size = sum(self.sizes_bytes) / len(self.sizes_bytes) if self.sizes_bytes else 0.0
        avg_cap = (
            sum(self.capture_durations_ms) / len(self.capture_durations_ms)
            if self.capture_durations_ms
            else 0.0
        )
        avg_res = (
            sum(self.restore_durations_ms) / len(self.restore_durations_ms)
            if self.restore_durations_ms
            else 0.0
        )
        # MB/hour = (avg_size_bytes / 1e6) * (3600 / interval_s)
        mb_per_hour = (
            (avg_size / (1024.0 * 1024.0)) * (3600.0 / max(1.0, self.interval_seconds))
            if avg_size > 0
            else 0.0
        )
        return {
            "checkpoint_count": len(self.sizes_bytes),
            "interval_seconds": self.interval_seconds,
            "avg_size_bytes": round(avg_size, 2),
            "avg_capture_ms": round(avg_cap, 4),
            "avg_restore_ms": round(avg_res, 4),
            "estimated_storage_mb_per_hour": round(mb_per_hour, 4),
        }
