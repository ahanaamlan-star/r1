"""Standalone MQTT QoS 1 deterministic sensor simulator container for TSD-SHDT."""

from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.request
from typing import Any, Dict, List

import paho.mqtt.client as mqtt
from fastapi import FastAPI
from pydantic import BaseModel

from tsd_shdt.models import DeviceMode, canonical_payload_hash
from tsd_shdt.simulator import DeviceProfile, build_device_roster

app = FastAPI(title="TSD-SHDT Sensor Simulator", version="0.1.0")

MQTT_HOST = os.getenv("MQTT_HOST", "mqtt-broker")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000")

_state_lock = threading.RLock()
_sim_state: Dict[str, Any] = {
    "seed": int(os.getenv("SIM_SEED", "42")),
    "num_devices": int(os.getenv("SIM_DEVICES", "12")),
    "scenario": os.getenv("SIM_SCENARIO", "mixed_adversarial"),
    "interval_s": float(os.getenv("SIM_INTERVAL_S", "1.5")),
    "running": True,
    "network_partition": False,
    "step": 0,
    "published_count": 0,
}

_profiles: List[DeviceProfile] = []
_seq_counters: Dict[str, int] = {}
_recent_events: Dict[str, Dict[str, Any]] = {}
_rng = random.Random(_sim_state["seed"])


def _init_roster(seed: int, num_devices: int, scenario: str) -> None:
    global _profiles, _seq_counters, _recent_events, _rng
    with _state_lock:
        _rng = random.Random(seed)
        _profiles = build_device_roster(
            num_devices=num_devices,
            seed=seed,
            scenario=scenario,
            compromised_fraction=0.25,
            total_steps=120,
        )
        _seq_counters = {p.device_id: 0 for p in _profiles}
        _recent_events = {}
        _sim_state["step"] = 0
        _sim_state["seed"] = seed
        _sim_state["num_devices"] = num_devices
        _sim_state["scenario"] = scenario

    # Register hidden ground-truth ONLY with isolated evaluator endpoint on backend
    try:
        malicious_modes = {
            DeviceMode.COMPROMISED,
            DeviceMode.COLLUDING,
            DeviceMode.ON_OFF,
            DeviceMode.BAD_MOUTHING,
            DeviceMode.REPLAYING,
            DeviceMode.DATA_POISONING,
        }
        labels = [
            {
                "device_id": p.device_id,
                "window_start": 0.0,
                "window_end": 9999999999.0,
                "is_malicious": p.mode in malicious_modes,
                "attack_type": p.mode.value,
            }
            for p in _profiles
        ]
        data = json.dumps({"run_tag": "live", "labels": labels}).encode("utf-8")
        req = urllib.request.Request(
            f"{BACKEND_URL}/api/evaluator/ground-truth",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=2.0)
    except Exception:
        pass


class ScenarioConfigRequest(BaseModel):
    seed: int = 42
    num_devices: int = 12
    scenario: str = "mixed_adversarial"
    interval_s: float = 1.5


@app.get("/health")
def health() -> Dict[str, Any]:
    with _state_lock:
        return {"status": "ok", **_sim_state}


@app.post("/configure")
def configure(req: ScenarioConfigRequest) -> Dict[str, Any]:
    with _state_lock:
        _sim_state["interval_s"] = max(0.3, req.interval_s)
    _init_roster(req.seed, req.num_devices, req.scenario)
    return {"status": "reconfigured", **_sim_state}


@app.post("/partition/{enabled}")
def set_partition(enabled: bool) -> Dict[str, Any]:
    with _state_lock:
        _sim_state["network_partition"] = enabled
    return {"network_partition": enabled}


def _mqtt_publisher_loop() -> None:
    client = mqtt.Client(client_id=f"tsd-sim-{os.getpid()}")
    while True:
        try:
            client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
            client.loop_start()
            break
        except Exception:
            time.sleep(2.0)

    _init_roster(_sim_state["seed"], _sim_state["num_devices"], _sim_state["scenario"])
    malicious_modes = {
        DeviceMode.COMPROMISED,
        DeviceMode.COLLUDING,
        DeviceMode.ON_OFF,
        DeviceMode.BAD_MOUTHING,
        DeviceMode.REPLAYING,
        DeviceMode.DATA_POISONING,
    }

    while True:
        with _state_lock:
            running = _sim_state["running"]
            partitioned = _sim_state["network_partition"]
            interval = _sim_state["interval_s"]
            step = _sim_state["step"]
            profiles = list(_profiles)

        if running and not partitioned and profiles:
            now = time.time()
            last_clean_ev_id = None
            for idx, p in enumerate(profiles):
                if p.mode == DeviceMode.INTERMITTENT and _rng.random() < 0.2:
                    continue

                active_attack = p.mode in malicious_modes and step >= 6
                if p.mode == DeviceMode.ON_OFF and active_attack:
                    active_attack = ((step - 6) // 4) % 2 == 0

                if (
                    p.mode == DeviceMode.REPLAYING
                    and active_attack
                    and p.device_id in _recent_events
                ):
                    stale = dict(_recent_events[p.device_id])
                    stale["event_timestamp"] = now
                    client.publish(
                        f"tsd/telemetry/{p.device_id}", json.dumps(stale), qos=1
                    )
                    with _state_lock:
                        _sim_state["published_count"] += 1
                    continue

                _seq_counters[p.device_id] += 1
                seq = _seq_counters[p.device_id]
                ev_id = f"live_{_sim_state['seed']}_{p.device_id}_{seq}_{int(now*1000)%100000}"

                temp = 45.0 + _rng.gauss(0.0, 1.5)
                vib = 1.4 + abs(_rng.gauss(0.0, 0.2))
                pres = 101.3 + _rng.gauss(0.0, 0.4)
                rt_ms = 18.0 + abs(_rng.gauss(0.0, 3.0))
                err = False
                net_stab = min(1.0, max(0.85, _rng.gauss(0.96, 0.02)))

                if p.mode == DeviceMode.NOISY:
                    temp += _rng.gauss(0.0, 5.0)
                    rt_ms += abs(_rng.gauss(0.0, 15.0))
                    net_stab = min(1.0, max(0.68, _rng.gauss(0.84, 0.05)))
                elif active_attack:
                    if p.mode == DeviceMode.DATA_POISONING:
                        temp = 360.0 + _rng.uniform(0.0, 40.0)
                        vib = 82.0
                        rt_ms += 90.0
                    elif p.mode in (DeviceMode.COMPROMISED, DeviceMode.ON_OFF):
                        err = _rng.random() < 0.75
                        rt_ms += _rng.uniform(110.0, 210.0)
                        net_stab = _rng.uniform(0.25, 0.55)

                payload = {
                    "temperature": round(temp, 3),
                    "vibration": round(vib, 3),
                    "pressure": round(pres, 3),
                }
                deps = [last_clean_ev_id] if (last_clean_ev_id and step % 5 == 2 and idx % 3 == 1) else []
                msg = {
                    "event_id": ev_id,
                    "device_id": p.device_id,
                    "sequence_no": seq,
                    "event_timestamp": now,
                    "schema_version": "1.0",
                    "payload": payload,
                    "payload_hash": canonical_payload_hash(payload),
                    "depends_on": deps,
                    "deadline_ts": now + 10.0,
                    "priority_hint": 3 if p.is_safety_critical else 1,
                    "is_safety_critical": p.is_safety_critical,
                    "response_time_ms": round(rt_ms, 2),
                    "error_flag": err,
                    "network_stability": round(net_stab, 4),
                }
                if seq == 1:
                    _recent_events[p.device_id] = msg
                if p.mode not in malicious_modes:
                    last_clean_ev_id = ev_id

                info = client.publish(f"tsd/telemetry/{p.device_id}", json.dumps(msg), qos=1)
                info.wait_for_publish(timeout=1.0)
                with _state_lock:
                    _sim_state["published_count"] += 1

            # Peer recommendations every 3 steps
            if step % 3 == 0 and len(profiles) > 1:
                for i, r in enumerate(profiles):
                    for offset in (1, 2, 3):
                        subj = profiles[(i + offset) % len(profiles)]
                        if r.mode == DeviceMode.COLLUDING:
                            sc = 0.95 if subj.mode in malicious_modes else 0.15
                        elif r.mode == DeviceMode.BAD_MOUTHING:
                            sc = 0.08 if subj.mode not in malicious_modes else 0.85
                        else:
                            sc = 0.20 if (subj.mode in malicious_modes and step >= 6) else 0.88
                        rec = {
                            "recommender_id": r.device_id,
                            "subject_id": subj.device_id,
                            "score": round(max(0.0, min(1.0, sc + _rng.gauss(0.0, 0.05))), 4),
                            "timestamp": now,
                        }
                        client.publish(f"tsd/recommendations/{r.device_id}", json.dumps(rec), qos=1)

            with _state_lock:
                _sim_state["step"] += 1

        time.sleep(interval)


@app.on_event("startup")
def startup_event() -> None:
    t = threading.Thread(target=_mqtt_publisher_loop, daemon=True)
    t.start()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("SIM_PORT", "8002")))
