"""FastAPI backend, MQTT QoS 1 durable ingress, orchestrator, and API for TSD-SHDT."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import paho.mqtt.client as mqtt
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from experiments.run import load_config, run_full_suite
from tsd_shdt.anomaly_detector import ThresholdAnomalyDetector
from tsd_shdt.checkpoint_manager import CheckpointManager
from tsd_shdt.container_healer import (
    ALLOWED_CONTAINERS,
    ContainerHealer,
    DockerSocketWorkerDriver,
    InProcessWorkerDriver,
    detect_criu_support,
)
from tsd_shdt.dt_worker_core import DTWorkerCore
from tsd_shdt.evaluator import GroundTruthStore, compute_classification_metrics
from tsd_shdt.models import (
    BaselineMode,
    CheckpointRecord,
    DegradationLevel,
    HiddenGroundTruthLabel,
    PeerRecommendation,
    QuarantineStatus,
    RecoveryState,
    TelemetryEvent,
    TrustConfig,
    canonical_payload_hash,
)
from tsd_shdt.recovery_orchestrator import RecoveryOrchestrator
from tsd_shdt.replay_engine import ReplayEngine
from tsd_shdt.storage import OperationalStore
from tsd_shdt.trust_engine import TrustEngine

DATA_DIR = Path(os.getenv("TSD_DATA_DIR", "/data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = str(DATA_DIR / "tsd_operational.db")
GT_DB_PATH = str(DATA_DIR / "tsd_hidden_ground_truth.db")
CKPT_DIR = str(DATA_DIR / "checkpoints")
RESULTS_DIR = Path(os.getenv("TSD_RESULTS_DIR", "/app/RESULTS"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MQTT_HOST = os.getenv("MQTT_HOST", "mqtt-broker")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
WORKER_URL = os.getenv("WORKER_URL", "http://dt-worker:8001")
SIMULATOR_URL = os.getenv("SIMULATOR_URL", "http://sensor-simulator:8002")
USE_DOCKER_WORKER = os.getenv("USE_DOCKER_WORKER", "true").lower() == "true"

app = FastAPI(title="TSD-SHDT Backend & Orchestrator", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core singletons
store = OperationalStore(DB_PATH)
gt_store = GroundTruthStore(GT_DB_PATH)
trust_engine = TrustEngine(TrustConfig())
ckpt_mgr = CheckpointManager(CKPT_DIR, store=store, interval_seconds=30.0)
replay_engine = ReplayEngine(store=store, trust_engine=trust_engine, retention_seconds=120.0)
anomaly_detector = ThresholdAnomalyDetector()

# Worker driver: external container in Docker Compose or in-process fallback
fallback_core = DTWorkerCore(worker_id="tsd-dt-worker-local")
if USE_DOCKER_WORKER:
    worker_driver = DockerSocketWorkerDriver(
        container_name="tsd-dt-worker",
        worker_url=WORKER_URL,
    )
else:
    worker_driver = InProcessWorkerDriver(fallback_core)

healer = ContainerHealer(driver=worker_driver)
orchestrator = RecoveryOrchestrator(
    store=store,
    checkpoint_manager=ckpt_mgr,
    replay_engine=replay_engine,
    trust_engine=trust_engine,
    healer=healer,
    baseline_mode=BaselineMode.A5_FULL_TSD_SHDT,
)

_runtime_lock = threading.RLock()
_runtime_stats: Dict[str, Any] = {
    "ingested_count": 0,
    "applied_count": 0,
    "worker_failure_onset_ts": None,
    "experiment_running": False,
    "experiment_progress": "IDLE",
    "last_experiment_summary": None,
    "criu_support": detect_criu_support(),
    "use_docker_worker": USE_DOCKER_WORKER,
}


def _http_json(method: str, url: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except Exception as exc:
        return 503, {"error": str(exc)}


def _worker_apply(ev: TelemetryEvent) -> Tuple[bool, str]:
    if USE_DOCKER_WORKER:
        code, body = _http_json("POST", f"{WORKER_URL}/apply", {"event": ev.to_dict()})
        if code == 200:
            return bool(body.get("ok")), str(body.get("reason", "OK"))
        return False, "WORKER_UNREACHABLE"
    return fallback_core.apply_event(ev)


def _worker_restore(ckpt: CheckpointRecord) -> None:
    if USE_DOCKER_WORKER:
        _http_json("POST", f"{WORKER_URL}/restore", {"checkpoint": ckpt.to_dict()})
    else:
        fallback_core.restore_from_checkpoint(ckpt)


def _worker_verify() -> Tuple[bool, List[str]]:
    if USE_DOCKER_WORKER:
        code, body = _http_json("GET", f"{WORKER_URL}/verify")
        if code == 200:
            return bool(body.get("ok")), list(body.get("issues", []))
        return False, ["WORKER_VERIFY_UNREACHABLE"]
    return fallback_core.verify_invariants()


def _worker_degrade(sys_util: float) -> DegradationLevel:
    if USE_DOCKER_WORKER:
        code, body = _http_json("POST", f"{WORKER_URL}/degrade", {"sys_util": sys_util})
        if code == 200:
            return DegradationLevel(int(body.get("degradation_level", 0)))
        return DegradationLevel.NORMAL
    return fallback_core.evaluate_degradation_from_load(sys_util)


def _capture_worker_checkpoint(meta: Optional[Dict[str, Any]] = None) -> CheckpointRecord:
    w_state = worker_driver.get_worker_state()
    dt_state = {
        "worker_id": w_state.get("worker_id", "tsd-dt-worker"),
        "degradation_level": w_state.get("degradation_level", 0),
        "analytics_mode": w_state.get("analytics_mode", "FULL"),
        "device_states": w_state.get("device_states", {}),
        "total_applied": w_state.get("total_applied", 0),
        "safety_critical_applied": w_state.get("safety_critical_applied", 0),
        "non_critical_skipped_by_degradation": w_state.get("non_critical_skipped_by_degradation", 0),
        "asset_health_index": w_state.get("asset_health_index", 1.0),
        "mean_temperature": w_state.get("mean_temperature", 42.0),
        "mean_vibration": w_state.get("mean_vibration", 1.2),
        "state_version": w_state.get("state_version", 0),
    }
    return ckpt_mgr.capture(
        dt_state=dt_state,
        device_offsets=w_state.get("device_offsets", {}),
        last_event_ids=w_state.get("last_event_ids", {}),
        applied_event_ids=w_state.get("applied_event_ids", []),
        metadata=meta or {"source": "periodic_or_manual"},
    )


def _handle_incoming_event(ev: TelemetryEvent) -> Dict[str, Any]:
    """Durable ingress pipeline: persist BEFORE routing/acknowledging."""
    with _runtime_lock:
        inserted, persist_reason = store.persist_event(ev)
        if not inserted:
            return {"persisted": False, "reason": persist_reason}
        _runtime_stats["ingested_count"] += 1

        # Update trust from observable event quality
        ev_trust = trust_engine.update(ev)
        store.upsert_device_trust(ev_trust, last_sequence_no=ev.sequence_no)

        # Evaluate lightweight threshold detector
        healthy, h_info = worker_driver.is_healthy()
        cpu_u = float(h_info.get("cpu_util", 0.25))
        mem_u = float(h_info.get("mem_util", 0.30))
        rt_dev = min(1.0, max(0.0, (ev.response_time_ms - 20.0) / 200.0))
        sig = anomaly_detector.evaluate(
            timestamp=ev.ingest_timestamp,
            rt_deviation=rt_dev,
            error_rate=1.0 if ev.error_flag else 0.0,
            cpu_util=cpu_u,
            mem_util=mem_u,
            network_stability=ev.network_stability,
        )
        if sig.is_anomaly:
            store.record_anomaly_alert(sig)

        # Quarantine check (if trust-aware mode)
        use_trust = orchestrator.baseline_mode in (
            BaselineMode.A3_TRUST_AWARE_REPLAY,
            BaselineMode.A4_MICRO_HEALING,
            BaselineMode.A5_FULL_TSD_SHDT,
        )
        if use_trust and (ev_trust.quarantined or ev_trust.composite_trust < trust_engine.config.low_threshold):
            store.update_event_status(ev.event_id, "QUARANTINED")
            store.add_quarantine_entry(ev, ev_trust.reason_codes, ev_trust.composite_trust)
            return {"persisted": True, "action": "QUARANTINED"}

        # If worker is isolated or unhealthy, leave event durably PERSISTED for replay!
        if healer.traffic_isolated or not healthy:
            if not healthy and _runtime_stats["worker_failure_onset_ts"] is None:
                _runtime_stats["worker_failure_onset_ts"] = time.time()
            return {"persisted": True, "action": "BUFFERED_FOR_REPLAY"}

        ok, reason = _worker_apply(ev)
        if ok:
            store.update_event_status(ev.event_id, "APPLIED", applied_at=time.time())
            _runtime_stats["applied_count"] += 1
            if ckpt_mgr.should_checkpoint():
                _capture_worker_checkpoint({"trigger": "periodic_cadence"})
            return {"persisted": True, "action": "APPLIED"}
        return {"persisted": True, "action": f"BUFFERED:{reason}"}


def _mqtt_subscriber_thread() -> None:
    if not USE_DOCKER_WORKER:
        return
    client = mqtt.Client(client_id=f"tsd-backend-ingress-{os.getpid()}")

    def on_connect(c: Any, userdata: Any, flags: Any, rc: int) -> None:
        c.subscribe("tsd/telemetry/#", qos=1)
        c.subscribe("tsd/recommendations/#", qos=1)
        store.log("INFO", "mqtt_ingress", "Connected to Mosquitto broker with QoS 1")

    def on_message(c: Any, userdata: Any, msg: Any) -> None:
        try:
            data = json.loads(msg.payload.decode("utf-8"))
            if msg.topic.startswith("tsd/telemetry/"):
                data["ingest_timestamp"] = time.time()
                ev = TelemetryEvent.from_dict(data)
                _handle_incoming_event(ev)
            elif msg.topic.startswith("tsd/recommendations/"):
                rec = PeerRecommendation(
                    recommender_id=str(data["recommender_id"]),
                    subject_id=str(data["subject_id"]),
                    score=float(data["score"]),
                    timestamp=float(data.get("timestamp", time.time())),
                )
                trust_engine.submit_recommendation(rec)
        except Exception as exc:
            store.log("ERROR", "mqtt_ingress", f"Malformed MQTT payload: {exc}")

    client.on_connect = on_connect
    client.on_message = on_message
    while True:
        try:
            client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
            client.loop_forever()
        except Exception:
            time.sleep(2.0)


@app.on_event("startup")
def startup() -> None:
    t = threading.Thread(target=_mqtt_subscriber_thread, daemon=True)
    t.start()
    store.log("INFO", "backend", "TSD-SHDT Backend started", {"use_docker_worker": USE_DOCKER_WORKER})


# ---- Health & Overview ----

@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "tsd-shdt-backend", "time": time.time()}


@app.get("/ready")
def ready() -> Dict[str, Any]:
    return {"ready": True, "db_path": DB_PATH}


def _build_overview_payload() -> Dict[str, Any]:
    w_state = worker_driver.get_worker_state()
    healthy, _ = worker_driver.is_healthy()
    ready_flag, _ = worker_driver.is_ready()
    devices = store.get_devices()
    bands = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for d in devices:
        b = d.get("trust_band", "MEDIUM")
        bands[b] = bands.get(b, 0) + 1

    return {
        "timestamp": time.time(),
        "orchestrator_state": orchestrator.state.value,
        "baseline_mode": orchestrator.baseline_mode.value,
        "worker": {
            "healthy": healthy,
            "ready": ready_flag,
            "health_score": w_state.get("health_score", 0.0),
            "cpu_util": w_state.get("cpu_util", 0.0),
            "mem_util": w_state.get("mem_util", 0.0),
            "degradation_level": w_state.get("degradation_level", 0),
            "analytics_mode": w_state.get("analytics_mode", "FULL"),
            "restart_count": w_state.get("restart_count", 0),
            "total_applied": w_state.get("total_applied", 0),
            "asset_health_index": w_state.get("asset_health_index", 1.0),
            "mean_temperature": w_state.get("mean_temperature", 42.0),
            "mean_vibration": w_state.get("mean_vibration", 1.2),
        },
        "ingress": {
            "ingested_count": _runtime_stats["ingested_count"],
            "backlog_count": store.get_backlog_count(),
            "event_counts": store.get_event_counts_by_status(),
        },
        "trust_summary": {
            "device_count": len(devices),
            "bands": bands,
            "quarantined_devices": sum(1 for d in devices if d.get("quarantined")),
            "thresholds_calibrated": trust_engine.config.thresholds_calibrated,
            "calibration_note": trust_engine.config.calibration_note,
            "high_threshold": trust_engine.config.high_threshold,
            "low_threshold": trust_engine.config.low_threshold,
        },
        "checkpoints": ckpt_mgr.get_overhead_summary(),
        "recent_recoveries": store.get_recovery_runs(limit=10),
        "recent_anomalies": store.get_anomaly_alerts(limit=10),
        "allowlisted_containers": sorted(ALLOWED_CONTAINERS),
        "criu_support": _runtime_stats["criu_support"],
        "experiment_status": {
            "running": _runtime_stats["experiment_running"],
            "progress": _runtime_stats["experiment_progress"],
        },
    }


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    return _build_overview_payload()


@app.get("/api/twin")
def get_digital_twin() -> Dict[str, Any]:
    w_state = worker_driver.get_worker_state()
    events = store.get_recent_events(limit=60)
    return {
        "worker_state": w_state,
        "recent_events": [e.to_dict() for e in events],
        "ordering_policy": "per-device FIFO + causal DAG + trust/deadline/age priority among ready streams",
    }


@app.get("/api/trust")
def get_trust_state() -> Dict[str, Any]:
    devices = store.get_devices()
    evidence = {k: v.to_dict() for k, v in trust_engine.get_all_evidence().items()}
    return {
        "devices": devices,
        "latest_evidence": evidence,
        "history": store.get_trust_history(limit=150),
        "quarantine": store.get_quarantine_entries(limit=100),
        "config": {
            "high_threshold": trust_engine.config.high_threshold,
            "low_threshold": trust_engine.config.low_threshold,
            "thresholds_calibrated": trust_engine.config.thresholds_calibrated,
            "calibration_note": trust_engine.config.calibration_note,
            "robust_aggregation": trust_engine.config.robust_aggregation,
            "max_recommender_share": trust_engine.config.max_recommender_share,
            "cold_start_prior": trust_engine.config.cold_start_prior,
        },
    }


class QuarantineReviewRequest(BaseModel):
    note: str = ""


@app.post("/api/quarantine/{quarantine_id}/release")
def release_quarantine(quarantine_id: int, req: QuarantineReviewRequest) -> Dict[str, Any]:
    row = store.review_quarantine_entry(quarantine_id, QuarantineStatus.RELEASED, req.note)
    if row is None:
        raise HTTPException(status_code=404, detail="Quarantine entry not found")
    trust_engine.set_quarantine(row["device_id"], False)
    store.log("INFO", "quarantine", f"Manually released {row['event_id']}", {"device_id": row["device_id"]})
    return {"status": "RELEASED", "entry": row}


@app.post("/api/quarantine/{quarantine_id}/reject")
def reject_quarantine(quarantine_id: int, req: QuarantineReviewRequest) -> Dict[str, Any]:
    row = store.review_quarantine_entry(quarantine_id, QuarantineStatus.REJECTED, req.note)
    if row is None:
        raise HTTPException(status_code=404, detail="Quarantine entry not found")
    store.log("INFO", "quarantine", f"Rejected quarantined event {row['event_id']}", {"device_id": row["device_id"]})
    return {"status": "REJECTED", "entry": row}


@app.get("/api/recovery")
def get_recovery_timeline() -> Dict[str, Any]:
    return {
        "state": orchestrator.state.value,
        "baseline_mode": orchestrator.baseline_mode.value,
        "checkpoints": store.list_checkpoints(limit=30),
        "checkpoint_overhead": ckpt_mgr.get_overhead_summary(),
        "recovery_runs": store.get_recovery_runs(limit=25),
        "transitions": store.get_recovery_transitions(limit=150),
        "scenarios": store.get_scenarios(limit=25),
    }


# ---- Scenario & Fault Injection ----

class ScenarioInjectRequest(BaseModel):
    action: str
    seed: int = 42
    scenario: str = "mixed_adversarial"
    num_devices: int = 12
    baseline_mode: str = "A5"
    sys_util: float = 0.88
    allocate_mb: int = 16


@app.post("/api/scenarios/inject")
def inject_scenario(req: ScenarioInjectRequest) -> Dict[str, Any]:
    act = req.action
    sc_id = f"sc_{int(time.time()*1000)}_{uuid.uuid4().hex[:5]}"
    store.record_scenario(sc_id, act, req.seed, req.model_dump(), "EXECUTING")

    if act == "kill_worker":
        _runtime_stats["worker_failure_onset_ts"] = time.time()
        ok, msg = worker_driver.stop_worker()
        if USE_DOCKER_WORKER and not ok:
            # Also mark crash endpoint if container stop failed
            _http_json("POST", f"{WORKER_URL}/fault/crash")
        return {"action": act, "ok": ok, "message": msg}

    if act == "restart_worker":
        ok, msg = worker_driver.restart_worker()
        return {"action": act, "ok": ok, "message": msg}

    if act == "trigger_checkpoint":
        rec = _capture_worker_checkpoint({"trigger": "manual_dashboard"})
        return {"action": act, "checkpoint": rec.to_dict()}

    if act == "corrupt_latest_checkpoint":
        ckpts = store.list_checkpoints(limit=1)
        if not ckpts:
            raise HTTPException(status_code=400, detail="No checkpoints exist to corrupt")
        p = Path(ckpts[0]["storage_path"])
        if p.exists():
            p.write_text('{"checksum":"corrupted","payload":{"tampered":true}}', encoding="utf-8")
        return {"action": act, "corrupted_checkpoint_id": ckpts[0]["checkpoint_id"]}

    if act == "trigger_recovery":
        onset = _runtime_stats.get("worker_failure_onset_ts") or (time.time() - 1.0)
        summary = orchestrator.execute_recovery(
            trigger="MANUAL_OR_DETECTED_FAILURE",
            failure_onset_ts=onset,
            detection_ts=time.time(),
            worker_apply_fn=_worker_apply,
            worker_restore_fn=_worker_restore,
            worker_verify_fn=_worker_verify,
            worker_degrade_fn=_worker_degrade,
            sys_util=req.sys_util if req.sys_util > 0.75 else 0.35,
        )
        _runtime_stats["worker_failure_onset_ts"] = None
        return {"action": act, "recovery": summary}

    if act in ("cpu_overload", "memory_pressure"):
        payload = {
            "cpu_util": 0.93 if act == "cpu_overload" else 0.45,
            "mem_util": 0.92 if act == "memory_pressure" else 0.40,
            "error_rate": 0.15,
            "network_stability": 0.80,
            "allocate_mb": req.allocate_mb if act == "memory_pressure" else 0,
        }
        if USE_DOCKER_WORKER:
            code, body = _http_json("POST", f"{WORKER_URL}/fault/overload", payload)
            return {"action": act, "code": code, "worker": body}
        fallback_core.cpu_util = payload["cpu_util"]
        fallback_core.mem_util = payload["mem_util"]
        lvl = fallback_core.evaluate_degradation_from_load(max(payload["cpu_util"], payload["mem_util"]))
        return {"action": act, "degradation_level": int(lvl.value)}

    if act == "reset_faults":
        if USE_DOCKER_WORKER:
            code, body = _http_json("POST", f"{WORKER_URL}/fault/reset")
            _http_json("POST", f"{SIMULATOR_URL}/partition/false")
            return {"action": act, "code": code, "worker": body}
        fallback_core.set_degradation(DegradationLevel.NORMAL)
        return {"action": act, "status": "RESET"}

    if act in ("network_partition_on", "network_partition_off"):
        enabled = act == "network_partition_on"
        if USE_DOCKER_WORKER:
            code, body = _http_json("POST", f"{SIMULATOR_URL}/partition/{str(enabled).lower()}")
            return {"action": act, "code": code, "simulator": body}
        return {"action": act, "partition": enabled}

    if act == "configure_simulator":
        if USE_DOCKER_WORKER:
            code, body = _http_json(
                "POST",
                f"{SIMULATOR_URL}/configure",
                {
                    "seed": req.seed,
                    "num_devices": req.num_devices,
                    "scenario": req.scenario,
                    "interval_s": 1.5,
                },
            )
            return {"action": act, "code": code, "simulator": body}
        return {"action": act, "note": "Local fallback simulator configured"}

    if act == "set_baseline":
        orchestrator.baseline_mode = BaselineMode(req.baseline_mode)
        return {"action": act, "baseline_mode": orchestrator.baseline_mode.value}

    if act in ("inject_duplicate_delayed", "inject_replay_attack", "inject_data_poisoning"):
        now = time.time()
        dev_id = "dev-0001"
        if act == "inject_data_poisoning":
            payload = {"temperature": 420.0, "vibration": 99.0, "pressure": 250.0}
            ev = TelemetryEvent(
                event_id=f"inj_poison_{int(now*1000)}",
                device_id=dev_id,
                sequence_no=999999,
                event_timestamp=now,
                ingest_timestamp=now,
                schema_version="1.0",
                payload=payload,
                payload_hash=canonical_payload_hash(payload),
                response_time_ms=190.0,
                error_flag=True,
                network_stability=0.30,
            )
            return {"action": act, "result": _handle_incoming_event(ev)}

        recent = store.get_recent_events(limit=5)
        if recent:
            target = recent[0]
            stale = TelemetryEvent.from_dict({**target.to_dict(), "ingest_timestamp": now})
            return {"action": act, "result": _handle_incoming_event(stale), "replayed_event_id": stale.event_id}
        return {"action": act, "result": "NO_PRIOR_EVENT"}

    if act == "long_outage":
        expired = store.expire_events_before(time.time() + 1.0)
        return {"action": act, "expired_events": expired}

    raise HTTPException(status_code=400, detail=f"Unsupported scenario action: {act}")


# ---- Isolated Evaluator Endpoints ----

class GroundTruthUpload(BaseModel):
    run_tag: str = "live"
    labels: List[Dict[str, Any]]


@app.post("/api/evaluator/ground-truth")
def upload_ground_truth(req: GroundTruthUpload) -> Dict[str, Any]:
    labels = [
        HiddenGroundTruthLabel(
            device_id=str(x["device_id"]),
            window_start=float(x.get("window_start", 0.0)),
            window_end=float(x.get("window_end", 9999999999.0)),
            is_malicious=bool(x["is_malicious"]),
            attack_type=str(x.get("attack_type", "unknown")),
        )
        for x in req.labels
    ]
    gt_store.save_labels(req.run_tag, labels)
    return {"saved": len(labels), "run_tag": req.run_tag}


@app.get("/api/evaluator/metrics")
def get_evaluator_metrics(run_tag: str = "live") -> Dict[str, Any]:
    labels = gt_store.get_labels(run_tag)
    if not labels:
        return {"status": "NO_GROUND_TRUTH_LOADED", "metrics": None}
    devices = {d["device_id"]: bool(d["quarantined"]) for d in store.get_devices()}
    return {"status": "OK", "metrics": compute_classification_metrics(devices, labels)}


# ---- Experiments ----

class ExperimentRunRequest(BaseModel):
    seeds: int = Field(default=10, ge=1, le=50)
    quick: bool = True


@app.post("/api/experiments/run")
def start_experiment(req: ExperimentRunRequest) -> Dict[str, Any]:
    if _runtime_stats["experiment_running"]:
        raise HTTPException(status_code=409, detail="Experiment already running")

    def _worker_thread() -> None:
        _runtime_stats["experiment_running"] = True
        _runtime_stats["experiment_progress"] = f"RUNNING ({req.seeds} seeds)"
        try:
            cfg_path = Path("configs/default.json")
            cfg = load_config(str(cfg_path)) if cfg_path.exists() else {}
            res = run_full_suite(cfg, out_dir=str(RESULTS_DIR), seeds_override=req.seeds, quick=req.quick)
            _runtime_stats["last_experiment_summary"] = {
                "seeds": res["seeds_count"],
                "baselines": res["baselines"],
                "completed_at": time.time(),
            }
            _runtime_stats["experiment_progress"] = "COMPLETED"
        except Exception as exc:
            _runtime_stats["experiment_progress"] = f"FAILED: {exc}"
        finally:
            _runtime_stats["experiment_running"] = False

    threading.Thread(target=_worker_thread, daemon=True).start()
    return {"status": "STARTED", "seeds": req.seeds, "quick": req.quick}


@app.get("/api/experiments/results")
def get_experiment_results() -> Dict[str, Any]:
    agg_path = RESULTS_DIR / "summary_aggregate.json"
    if not agg_path.exists():
        return {
            "status": "NOT_RUN",
            "message": "No executed experiment results found yet. Run: python3 -m experiments.run --config configs/default.json --seeds 30",
        }

    def _read_json(name: str) -> Any:
        p = RESULTS_DIR / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    return {
        "status": "AVAILABLE",
        "aggregates": _read_json("summary_aggregate.json"),
        "statistical_tests": _read_json("statistical_tests.json"),
        "detector_comparison": _read_json("detector_comparison.json"),
        "adversarial_scenarios": _read_json("adversarial_scenarios.json"),
        "sensitivity": _read_json("sensitivity_results.json"),
        "environment": _read_json("environment_versions.json"),
        "config": _read_json("experiment_config_snapshot.json"),
    }


# ---- Logs & Exports ----

@app.get("/api/logs")
def get_logs(limit: int = 200) -> Dict[str, Any]:
    return {"logs": store.get_logs(limit=limit)}


@app.get("/api/export/{kind}")
def export_data(kind: str) -> Any:
    if kind == "events_csv":
        events = store.get_recent_events(limit=2000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["event_id", "device_id", "sequence_no", "event_timestamp", "ingest_timestamp", "status", "response_time_ms", "error_flag", "network_stability", "payload_hash"])
        for e in events:
            writer.writerow([e.event_id, e.device_id, e.sequence_no, e.event_timestamp, e.ingest_timestamp, e.status, e.response_time_ms, e.error_flag, e.network_stability, e.payload_hash])
        return PlainTextResponse(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=events.csv"})

    if kind == "summary_csv":
        p = RESULTS_DIR / "summary_aggregate.csv"
        if not p.exists():
            raise HTTPException(status_code=404, detail="summary_aggregate.csv not generated yet")
        return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=summary_aggregate.csv"})

    if kind == "raw_runs_json":
        p = RESULTS_DIR / "raw_runs.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail="raw_runs.json not generated yet")
        return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="application/json", headers={"Content-Disposition": "attachment; filename=raw_runs.json"})

    if kind == "config":
        p = Path("configs/default.json")
        if p.exists():
            return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="application/json")
        raise HTTPException(status_code=404, detail="Config not found")

    raise HTTPException(status_code=404, detail=f"Unknown export kind: {kind}")


# ---- Live WebSocket & SSE ----

@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(_build_overview_payload())
            await asyncio.sleep(1.5)
    except WebSocketDisconnect:
        return


@app.get("/api/stream")
async def sse_stream() -> StreamingResponse:
    async def event_gen():
        while True:
            yield f"data: {json.dumps(_build_overview_payload())}\n\n"
            await asyncio.sleep(1.5)

    return StreamingResponse(event_gen(), media_type="text/event-stream")
