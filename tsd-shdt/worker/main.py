"""Standalone Digital Twin Worker FastAPI container service."""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from tsd_shdt.models import CheckpointRecord, DegradationLevel, TelemetryEvent
from tsd_shdt.dt_worker_core import DTWorkerCore

app = FastAPI(title="TSD-SHDT Digital Twin Worker", version="0.1.0")
core = DTWorkerCore(worker_id=os.getenv("WORKER_ID", "tsd-dt-worker"))
_lock = threading.RLock()
_allocated_mem_mb: List[bytearray] = []


class ApplyRequest(BaseModel):
    event: Dict[str, Any]


class RestoreRequest(BaseModel):
    checkpoint: Dict[str, Any]


class DegradeRequest(BaseModel):
    sys_util: float


class FaultLoadRequest(BaseModel):
    cpu_util: float = 0.92
    mem_util: float = 0.90
    error_rate: float = 0.35
    network_stability: float = 0.50
    allocate_mb: int = 0


def _handle_sigterm(signum: int, frame: Any) -> None:
    with _lock:
        core.ready = False
    sys.exit(0)


signal.signal(signal.SIGTERM, _handle_sigterm)


@app.get("/health")
def health() -> Dict[str, Any]:
    with _lock:
        if not core.alive:
            raise HTTPException(status_code=503, detail="Worker simulated crash state")
        return {
            "alive": core.alive,
            "worker_id": core.worker_id,
            "health_score": core.container_health_score(),
            "cpu_util": core.cpu_util,
            "mem_util": core.mem_util,
            "error_rate": core.error_rate,
            "network_stability": core.network_stability,
        }


@app.get("/ready")
def ready() -> Dict[str, Any]:
    with _lock:
        if not (core.alive and core.ready):
            raise HTTPException(status_code=503, detail="Worker not ready")
        return {"ready": True, "worker_id": core.worker_id}


@app.get("/state")
def get_state() -> Dict[str, Any]:
    with _lock:
        return {
            "alive": core.alive,
            "ready": core.ready,
            "health_score": core.container_health_score(),
            "cpu_util": core.cpu_util,
            "mem_util": core.mem_util,
            "error_rate": core.error_rate,
            "network_stability": core.network_stability,
            "restart_count": core.restart_count,
            "device_offsets": core.device_offsets,
            "last_event_ids": core.last_event_ids,
            "applied_event_ids": core.applied_event_ids[-1000:],
            "state_hash": core.state_hash(),
            **core.export_state(),
        }


@app.post("/apply")
def apply_event(req: ApplyRequest) -> Dict[str, Any]:
    with _lock:
        ev = TelemetryEvent.from_dict(req.event)
        ok, reason = core.apply_event(ev)
        return {"ok": ok, "reason": reason, "total_applied": core.total_applied}


@app.post("/restore")
def restore_checkpoint(req: RestoreRequest) -> Dict[str, Any]:
    with _lock:
        c = req.checkpoint
        ckpt = CheckpointRecord(
            checkpoint_id=str(c["checkpoint_id"]),
            created_at=float(c["created_at"]),
            schema_version=str(c["schema_version"]),
            dt_state=dict(c["dt_state"]),
            device_offsets={str(k): int(v) for k, v in c["device_offsets"].items()},
            last_event_ids={str(k): str(v) for k, v in c["last_event_ids"].items()},
            applied_event_ids=[str(x) for x in c.get("applied_event_ids", [])],
            metadata=dict(c.get("metadata", {})),
            checksum=str(c["checksum"]),
            size_bytes=int(c.get("size_bytes", 0)),
            capture_duration_ms=0.0,
            write_throughput_mbps=0.0,
            valid=True,
        )
        core.restore_from_checkpoint(ckpt)
        core.ready = True
        core.alive = True
        return {"restored": True, "checkpoint_id": ckpt.checkpoint_id, "state_hash": core.state_hash()}


@app.get("/verify")
def verify() -> Dict[str, Any]:
    with _lock:
        ok, issues = core.verify_invariants()
        return {"ok": ok, "issues": issues, "state_hash": core.state_hash()}


@app.post("/degrade")
def degrade(req: DegradeRequest) -> Dict[str, Any]:
    with _lock:
        lvl = core.evaluate_degradation_from_load(req.sys_util)
        return {"degradation_level": int(lvl.value), "analytics_mode": core.analytics_mode}


@app.post("/fault/overload")
def inject_overload(req: FaultLoadRequest) -> Dict[str, Any]:
    with _lock:
        core.cpu_util = max(0.0, min(1.0, req.cpu_util))
        core.mem_util = max(0.0, min(1.0, req.mem_util))
        core.error_rate = max(0.0, min(1.0, req.error_rate))
        core.network_stability = max(0.0, min(1.0, req.network_stability))
        # Bounded reversible memory pressure allocation (capped at 64 MB)
        _allocated_mem_mb.clear()
        capped_mb = max(0, min(64, req.allocate_mb))
        if capped_mb > 0:
            _allocated_mem_mb.append(bytearray(capped_mb * 1024 * 1024))
        core.evaluate_degradation_from_load(max(core.cpu_util, core.mem_util))
        return {
            "status": "OVERLOAD_INJECTED",
            "health_score": core.container_health_score(),
            "degradation_level": int(core.degradation_level.value),
        }


@app.post("/fault/reset")
def reset_fault() -> Dict[str, Any]:
    with _lock:
        _allocated_mem_mb.clear()
        core.cpu_util = 0.22
        core.mem_util = 0.28
        core.error_rate = 0.01
        core.network_stability = 0.98
        core.set_degradation(DegradationLevel.NORMAL)
        core.alive = True
        core.ready = True
        return {"status": "FAULT_CLEARED", "health_score": core.container_health_score()}


@app.post("/fault/crash")
def crash_worker() -> Dict[str, Any]:
    with _lock:
        core.simulate_crash()
        return {"status": "WORKER_CRASHED", "alive": False, "ready": False}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("WORKER_PORT", "8001")))
