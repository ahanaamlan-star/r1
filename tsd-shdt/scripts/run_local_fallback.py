"""Zero-dependency Python stdlib local fallback API server for TSD-SHDT.

Runs the real OperationalStore, TrustEngine, CheckpointManager, ReplayEngine,
RecoveryOrchestrator, DTWorkerCore, and Simulator loop without requiring Docker or FastAPI.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from experiments.run import load_config, run_full_suite
from tsd_shdt.anomaly_detector import ThresholdAnomalyDetector
from tsd_shdt.checkpoint_manager import CheckpointManager
from tsd_shdt.container_healer import ContainerHealer, InProcessWorkerDriver, detect_criu_support
from tsd_shdt.dt_worker_core import DTWorkerCore
from tsd_shdt.evaluator import GroundTruthStore, compute_classification_metrics
from tsd_shdt.models import (
    BaselineMode,
    DegradationLevel,
    QuarantineStatus,
    TelemetryEvent,
    TrustConfig,
    canonical_payload_hash,
)
from tsd_shdt.recovery_orchestrator import RecoveryOrchestrator
from tsd_shdt.replay_engine import ReplayEngine
from tsd_shdt.simulator import build_device_roster, generate_workload
from tsd_shdt.storage import OperationalStore
from tsd_shdt.trust_engine import TrustEngine


class LocalFallbackRuntime:
    def __init__(self, data_dir: str = ".local_data", results_dir: str = "RESULTS") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.store = OperationalStore(str(self.data_dir / "ops.db"))
        self.gt_store = GroundTruthStore(str(self.data_dir / "gt.db"))
        self.trust_engine = TrustEngine(TrustConfig())
        self.ckpt_mgr = CheckpointManager(str(self.data_dir / "checkpoints"), self.store, interval_seconds=30.0)
        self.replay_engine = ReplayEngine(self.store, self.trust_engine, retention_seconds=120.0)
        self.worker = DTWorkerCore("tsd-dt-worker-fallback")
        self.driver = InProcessWorkerDriver(self.worker)
        self.healer = ContainerHealer(self.driver)
        self.orchestrator = RecoveryOrchestrator(
            self.store, self.ckpt_mgr, self.replay_engine, self.trust_engine, self.healer
        )
        self.detector = ThresholdAnomalyDetector()
        self.lock = threading.RLock()
        self.ingested = 0
        self.failure_onset_ts: float | None = None
        self.criu = detect_criu_support()
        self._seed_step = 0

    def step_simulation(self, scenario: str = "mixed_adversarial", seed: int = 42, num_devices: int = 10) -> int:
        with self.lock:
            profiles = build_device_roster(num_devices, seed=seed, scenario=scenario, total_steps=40)
            events, recs, truth = generate_workload(
                seed=seed,
                profiles=profiles,
                steps=5,
                start_ts=time.time(),
            )
            self.gt_store.save_labels("live", truth)
            for rc in recs:
                self.trust_engine.submit_recommendation(rc)
            applied = 0
            for ev in events:
                ins, _ = self.store.persist_event(ev)
                if not ins:
                    continue
                self.ingested += 1
                tr = self.trust_engine.update(ev)
                self.store.upsert_device_trust(tr, last_sequence_no=ev.sequence_no)
                if tr.quarantined:
                    self.store.update_event_status(ev.event_id, "QUARANTINED")
                    self.store.add_quarantine_entry(ev, tr.reason_codes, tr.composite_trust)
                    continue
                if self.worker.alive and self.worker.ready:
                    ok, _ = self.worker.apply_event(ev)
                    if ok:
                        self.store.update_event_status(ev.event_id, "APPLIED", applied_at=time.time())
                        applied += 1
            if self.worker.alive and self.ckpt_mgr.should_checkpoint():
                self.ckpt_mgr.capture(
                    self.worker.export_state(),
                    dict(self.worker.device_offsets),
                    dict(self.worker.last_event_ids),
                    list(self.worker.applied_event_ids),
                )
            return applied


def make_handler(rt: LocalFallbackRuntime):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self._send_json(200, {"ok": True})

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path
            if p == "/health":
                self._send_json(200, {"status": "ok", "mode": "stdlib_fallback"})
                return
            if p == "/api/overview":
                with rt.lock:
                    devs = rt.store.get_devices()
                    self._send_json(
                        200,
                        {
                            "timestamp": time.time(),
                            "orchestrator_state": rt.orchestrator.state.value,
                            "baseline_mode": rt.orchestrator.baseline_mode.value,
                            "worker": rt.driver.get_worker_state(),
                            "ingress": {
                                "ingested_count": rt.ingested,
                                "backlog_count": rt.store.get_backlog_count(),
                                "event_counts": rt.store.get_event_counts_by_status(),
                            },
                            "trust_summary": {
                                "device_count": len(devs),
                                "quarantined_devices": sum(1 for d in devs if d.get("quarantined")),
                                "thresholds_calibrated": rt.trust_engine.config.thresholds_calibrated,
                                "calibration_note": rt.trust_engine.config.calibration_note,
                            },
                            "checkpoints": rt.ckpt_mgr.get_overhead_summary(),
                            "recent_recoveries": rt.store.get_recovery_runs(limit=10),
                            "criu_support": rt.criu,
                        },
                    )
                return
            if p == "/api/experiments/results":
                agg = rt.results_dir / "summary_aggregate.json"
                if not agg.exists():
                    self._send_json(200, {"status": "NOT_RUN"})
                else:
                    self._send_json(200, {"status": "AVAILABLE", "aggregates": json.loads(agg.read_text())})
                return
            self._send_json(404, {"error": f"Unknown path {p}"})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    port = int(os.getenv("PORT", "8000"))
    rt = LocalFallbackRuntime()
    rt.step_simulation()
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(rt))
    print(f"TSD-SHDT local stdlib fallback backend listening on http://localhost:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
