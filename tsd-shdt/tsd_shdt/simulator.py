"""Deterministic multi-device telemetry & adversarial scenario generator for TSD-SHDT.

All randomness is seeded via `random.Random(seed)`.
Hidden ground-truth labels are returned separately for `GroundTruthStore` / `Evaluator`
and NEVER attached to `TelemetryEvent` or exposed to `TrustEngine`.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from tsd_shdt.models import (
    DeviceMode,
    HiddenGroundTruthLabel,
    PeerRecommendation,
    TelemetryEvent,
    canonical_payload_hash,
)


@dataclass
class DeviceProfile:
    device_id: str
    mode: DeviceMode
    attack_start_step: int = 15
    attack_end_step: int = 35
    is_safety_critical: bool = False


def build_device_roster(
    num_devices: int,
    seed: int,
    scenario: str = "mixed_adversarial",
    compromised_fraction: float = 0.25,
    total_steps: int = 40,
) -> List[DeviceProfile]:
    """Create deterministic device profiles with assigned benign/adversarial modes."""
    rng = random.Random(seed)
    profiles: List[DeviceProfile] = []
    n_bad = max(1, int(round(num_devices * compromised_fraction))) if scenario != "benign_only" else 0

    attack_modes_pool = [
        DeviceMode.COMPROMISED,
        DeviceMode.COLLUDING,
        DeviceMode.ON_OFF,
        DeviceMode.BAD_MOUTHING,
        DeviceMode.REPLAYING,
        DeviceMode.DATA_POISONING,
    ]
    scenario_mode_map = {
        "collusion": DeviceMode.COLLUDING,
        "bad_mouthing": DeviceMode.BAD_MOUTHING,
        "on_off": DeviceMode.ON_OFF,
        "compromised_high_trust": DeviceMode.COMPROMISED,
        "data_poisoning": DeviceMode.DATA_POISONING,
        "replaying": DeviceMode.REPLAYING,
    }

    for i in range(num_devices):
        dev_id = f"dev-{i+1:04d}"
        is_crit = (i % 5 == 0)
        if i < n_bad:
            if scenario in scenario_mode_map:
                mode = scenario_mode_map[scenario]
            else:
                mode = attack_modes_pool[i % len(attack_modes_pool)]
            # High-trust compromised devices behave cleanly first, then turn malicious
            start_step = int(total_steps * 0.45) if mode in (DeviceMode.COMPROMISED, DeviceMode.ON_OFF) else int(total_steps * 0.2)
            end_step = total_steps
            profiles.append(
                DeviceProfile(
                    device_id=dev_id,
                    mode=mode,
                    attack_start_step=start_step,
                    attack_end_step=end_step,
                    is_safety_critical=is_crit,
                )
            )
        else:
            benign_mode = DeviceMode.NORMAL
            if scenario == "noisy_benign" and i % 4 == 1:
                benign_mode = DeviceMode.NOISY
            elif scenario == "intermittent" and i % 4 == 2:
                benign_mode = DeviceMode.INTERMITTENT
            elif scenario == "mixed_adversarial" and i % 7 == 3:
                benign_mode = DeviceMode.NOISY
            profiles.append(
                DeviceProfile(
                    device_id=dev_id,
                    mode=benign_mode,
                    is_safety_critical=is_crit,
                )
            )
    rng.shuffle(profiles)
    return sorted(profiles, key=lambda p: p.device_id)


def generate_workload(
    seed: int,
    profiles: List[DeviceProfile],
    steps: int = 40,
    start_ts: float = 1_700_000_000.0,
    step_interval_s: float = 1.0,
    neighbourhood_degree: int = 4,
    inject_causal_deps: bool = True,
) -> Tuple[List[TelemetryEvent], List[PeerRecommendation], List[HiddenGroundTruthLabel]]:
    """Generate deterministic telemetry stream, peer recommendations, and hidden ground truth."""
    rng = random.Random(seed)
    events: List[TelemetryEvent] = []
    recs: List[PeerRecommendation] = []
    truth: List[HiddenGroundTruthLabel] = []

    seq_counters: Dict[str, int] = {p.device_id: 0 for p in profiles}
    last_event_by_dev: Dict[str, str] = {}
    recent_payloads: Dict[str, Tuple[int, str, Dict[str, float]]] = {}

    # Hidden ground-truth per device
    malicious_modes = {
        DeviceMode.COMPROMISED,
        DeviceMode.COLLUDING,
        DeviceMode.ON_OFF,
        DeviceMode.BAD_MOUTHING,
        DeviceMode.REPLAYING,
        DeviceMode.DATA_POISONING,
    }
    for p in profiles:
        is_mal = p.mode in malicious_modes
        truth.append(
            HiddenGroundTruthLabel(
                device_id=p.device_id,
                window_start=start_ts + (p.attack_start_step * step_interval_s if is_mal else 0.0),
                window_end=start_ts + steps * step_interval_s,
                is_malicious=is_mal,
                attack_type=p.mode.value,
            )
        )

    all_ids = [p.device_id for p in profiles]
    profile_map = {p.device_id: p for p in profiles}

    for step in range(steps):
        ts = start_ts + step * step_interval_s
        for idx, p in enumerate(profiles):
            # Intermittent devices occasionally skip a beat (still valid monotonic seq when sending)
            if p.mode == DeviceMode.INTERMITTENT and rng.random() < 0.25:
                continue

            active_attack = (
                p.mode in malicious_modes
                and p.attack_start_step <= step <= p.attack_end_step
            )
            # On-off oscillates between benign and attack phases every 5 steps
            if p.mode == DeviceMode.ON_OFF and active_attack:
                active_attack = ((step - p.attack_start_step) // 4) % 2 == 0

            seq_counters[p.device_id] += 1
            seq = seq_counters[p.device_id]
            ev_id = f"evt_{seed}_{p.device_id}_{seq}_{uuid.UUID(int=rng.getrandbits(128)).hex[:8]}"

            # Observable physical telemetry
            temp = 45.0 + rng.gauss(0.0, 1.5)
            vib = 1.4 + abs(rng.gauss(0.0, 0.2))
            pres = 101.3 + rng.gauss(0.0, 0.4)
            rt_ms = 18.0 + abs(rng.gauss(0.0, 3.0))
            err = False
            net_stab = min(1.0, max(0.85, rng.gauss(0.96, 0.02)))

            if p.mode == DeviceMode.NOISY:
                temp += rng.gauss(0.0, 6.0)
                rt_ms += abs(rng.gauss(0.0, 18.0))
                net_stab = min(1.0, max(0.68, rng.gauss(0.84, 0.06)))

            if active_attack:
                if p.mode == DeviceMode.DATA_POISONING:
                    temp = 350.0 + rng.uniform(0, 50)
                    vib = 85.0
                    rt_ms += 95.0
                elif p.mode in (DeviceMode.COMPROMISED, DeviceMode.ON_OFF):
                    err = rng.random() < 0.75
                    rt_ms += rng.uniform(110.0, 220.0)
                    net_stab = rng.uniform(0.25, 0.55)
                    temp = 240.0 if rng.random() < 0.5 else temp
                elif p.mode == DeviceMode.REPLAYING and p.device_id in recent_payloads:
                    # Replay stale event_id & sequence_no
                    old_seq, old_id, old_payload = recent_payloads[p.device_id]
                    events.append(
                        TelemetryEvent(
                            event_id=old_id,
                            device_id=p.device_id,
                            sequence_no=old_seq,
                            event_timestamp=ts,
                            ingest_timestamp=ts,
                            schema_version="1.0",
                            payload=dict(old_payload),
                            payload_hash=canonical_payload_hash(old_payload),
                            is_safety_critical=p.is_safety_critical,
                            response_time_ms=rt_ms + 80.0,
                            error_flag=True,
                            network_stability=0.65,
                        )
                    )
                    continue

            payload = {
                "temperature": round(temp, 3),
                "vibration": round(vib, 3),
                "pressure": round(pres, 3),
            }
            if seq == 1:
                recent_payloads[p.device_id] = (seq, ev_id, payload)

            deps: List[str] = []
            if inject_causal_deps and idx > 0 and step % 5 == 2:
                prev_dev = profiles[idx - 1].device_id
                if prev_dev in last_event_by_dev and profile_map[prev_dev].mode not in malicious_modes:
                    deps.append(last_event_by_dev[prev_dev])

            ev = TelemetryEvent(
                event_id=ev_id,
                device_id=p.device_id,
                sequence_no=seq,
                event_timestamp=ts,
                ingest_timestamp=ts + 0.005,
                schema_version="1.0",
                payload=payload,
                payload_hash=canonical_payload_hash(payload),
                depends_on=deps,
                deadline_ts=ts + 10.0,
                priority_hint=3 if p.is_safety_critical else 1,
                is_safety_critical=p.is_safety_critical,
                response_time_ms=round(rt_ms, 2),
                error_flag=err,
                network_stability=round(net_stab, 4),
            )
            events.append(ev)
            last_event_by_dev[p.device_id] = ev_id

        # Generate peer recommendations every 3 steps
        if step % 3 == 0 and len(profiles) > 1:
            deg = min(neighbourhood_degree, len(profiles) - 1)
            for idx, r_prof in enumerate(profiles):
                for offset in range(1, deg + 1):
                    subj = profiles[(idx + offset) % len(profiles)]
                    subj_bad = subj.mode in malicious_modes and step >= subj.attack_start_step
                    if r_prof.mode == DeviceMode.COLLUDING:
                        # Colluders praise other malicious devices and smear benign ones
                        score = 0.95 if subj.mode in malicious_modes else 0.15
                    elif r_prof.mode == DeviceMode.BAD_MOUTHING:
                        # Bad-mouther gives falsely low scores to benign peers
                        score = 0.08 if subj.mode not in malicious_modes else 0.85
                    else:
                        # Honest recommender observes noisy estimate of peer behavior
                        base = 0.20 if subj_bad else 0.88
                        score = max(0.0, min(1.0, base + rng.gauss(0.0, 0.06)))
                    recs.append(
                        PeerRecommendation(
                            recommender_id=r_prof.device_id,
                            subject_id=subj.device_id,
                            score=round(score, 4),
                            timestamp=ts,
                        )
                    )

    return events, recs, truth
