"""Causality-preserving, trust-prioritized durable replay engine for TSD-SHDT.

Enforces:
1. Per-device FIFO sequence continuity (trust NEVER reorders events within a device).
2. Cross-device causal dependency ordering (depends_on DAG).
3. Idempotent event application & duplicate suppression.
4. Trust-aware quarantine (held for manual review, never silently discarded).
5. Priority queue scheduling ONLY among causally ready independent stream heads,
   using trust score, backlog volume, deadline urgency, and age.
6. Explicit tracking of generated, persisted, eligible, replayed, duplicate_suppressed,
   skipped, expired, corrupted, quarantined, out_of_order_or_gap, and unrecoverable counts.
"""

from __future__ import annotations

import heapq
import math
import time
from collections import defaultdict, deque
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

from tsd_shdt.models import ReplayStats, TelemetryEvent, TrustConfig
from tsd_shdt.storage import OperationalStore
from tsd_shdt.trust_engine import TrustEngine


class ReplayEngine:
    """Replays durable buffered events after checkpoint restoration."""

    def __init__(
        self,
        store: OperationalStore,
        trust_engine: TrustEngine,
        retention_seconds: float = 120.0,
        replay_budget_seconds: float = 5.0,
        urgency_kappa: float = 0.5,
    ) -> None:
        self.store = store
        self.trust_engine = trust_engine
        self.retention_seconds = retention_seconds
        self.replay_budget_seconds = replay_budget_seconds
        self.urgency_kappa = urgency_kappa

    def replay_pending(
        self,
        apply_fn: Callable[[TelemetryEvent], Tuple[bool, str]],
        device_offsets: Dict[str, int],
        applied_ids: Set[str],
        trust_aware: bool = True,
        now_ts: Optional[float] = None,
        generated_count_override: Optional[int] = None,
        enforce_budget: bool = False,
    ) -> Tuple[ReplayStats, List[Dict[str, str]]]:
        """Replay all durable pending events after checkpoint offsets.

        Returns (ReplayStats, audit_log).
        """
        t0 = time.perf_counter()
        now = now_ts if now_ts is not None else time.time()
        stats = ReplayStats()
        audit: List[Dict[str, str]] = []

        # Expire events older than retention window before selecting eligible set
        retention_cutoff = now - self.retention_seconds
        expired_now = self.store.expire_events_before(retention_cutoff)
        stats.expired += expired_now
        stats.unrecoverable += expired_now

        counts = self.store.get_event_counts_by_status()
        total_persisted = sum(counts.values())
        stats.persisted = total_persisted
        stats.generated = (
            generated_count_override if generated_count_override is not None else total_persisted
        )

        # Fetch all durable candidate events after checkpoint offsets (including previously APPLIED
        # events whose effects were lost when rolling back to an earlier checkpoint).
        candidates = self.store.get_events_after(
            device_offsets=device_offsets,
            statuses=["PERSISTED", "PENDING_REPLAY", "APPLIED"],
            limit=50000,
        )

        # Partition into per-device FIFO queues (strictly sorted by sequence_no)
        per_device: Dict[str, Deque[TelemetryEvent]] = defaultdict(deque)
        seen_in_batch: Set[str] = set()

        for ev in sorted(candidates, key=lambda e: (e.device_id, e.sequence_no, e.ingest_timestamp)):
            # 1. Duplicate check (already applied OR duplicate event_id in batch OR stale sequence)
            if ev.event_id in applied_ids or ev.event_id in seen_in_batch:
                stats.duplicate_suppressed += 1
                self.store.update_event_status(ev.event_id, "DUPLICATE_SUPPRESSED")
                audit.append({"event_id": ev.event_id, "action": "DUPLICATE_SUPPRESSED"})
                continue
            seen_in_batch.add(ev.event_id)

            expected_next = device_offsets.get(ev.device_id, 0) + 1
            if ev.sequence_no < expected_next:
                stats.duplicate_suppressed += 1
                self.store.update_event_status(ev.event_id, "DUPLICATE_SUPPRESSED")
                audit.append({"event_id": ev.event_id, "action": "STALE_SEQ_DUPLICATE"})
                continue

            # 2. Integrity / corruption check
            if not ev.verify_hash():
                stats.corrupted += 1
                self.store.update_event_status(ev.event_id, "CORRUPTED")
                audit.append({"event_id": ev.event_id, "action": "CORRUPTED_HASH_MISMATCH"})
                continue

            # 3. Retention / expiry check
            if ev.ingest_timestamp < retention_cutoff:
                stats.expired += 1
                stats.unrecoverable += 1
                self.store.update_event_status(ev.event_id, "EXPIRED")
                audit.append({"event_id": ev.event_id, "action": "EXPIRED_RETENTION"})
                continue

            per_device[ev.device_id].append(ev)

        # Count eligible buffered events before trust/causal scheduling
        for q in per_device.values():
            stats.eligible += len(q)

        # Also include already expired events from DB status in expired count if none expired just now
        if expired_now == 0:
            stats.expired = counts.get("EXPIRED", 0)
            stats.unrecoverable = stats.expired

        # Priority queue of causally ready stream heads:
        # tuple: (-priority_score, event.ingest_timestamp, event.device_id, event.sequence_no, event)
        ready_heap: List[Tuple[float, float, str, int, TelemetryEvent]] = []
        in_heap_devices: Set[str] = set()
        # Reverse causal dependency index: dep_event_id -> set of blocked device_ids
        waiting_on_dep: Dict[str, Set[str]] = defaultdict(set)

        def compute_priority(ev: TelemetryEvent, backlog_len: int) -> float:
            age_s = max(0.0, now - ev.ingest_timestamp)
            urgency = 1.0 / (1.0 + math.exp(-self.urgency_kappa * min(20.0, age_s)))
            deadline_boost = 1.0
            if ev.deadline_ts is not None:
                rem = max(0.05, ev.deadline_ts - now)
                deadline_boost = min(5.0, 2.0 / rem)
            if ev.is_safety_critical:
                deadline_boost *= 2.0

            if not trust_aware:
                # Non-trust-aware baseline: age + FIFO order
                return urgency * deadline_boost

            t_score = self.trust_engine.get_trust_score(ev.device_id)
            total_eligible = max(1, stats.eligible)
            backlog_share = backlog_len / float(total_eligible)
            return max(0.001, t_score) * (1.0 + backlog_share) * urgency * deadline_boost

        def try_enqueue_device_head(dev_id: str) -> None:
            if dev_id in in_heap_devices:
                return
            q = per_device.get(dev_id)
            while q:
                head = q[0]
                expected_seq = device_offsets.get(dev_id, 0) + 1
                if head.sequence_no < expected_seq:
                    q.popleft()
                    stats.duplicate_suppressed += 1
                    self.store.update_event_status(head.event_id, "DUPLICATE_SUPPRESSED")
                    continue
                if head.sequence_no > expected_seq:
                    # Sequence gap: cannot advance this device past missing sequence_no
                    stats.out_of_order_or_gap += 1
                    audit.append(
                        {
                            "event_id": head.event_id,
                            "action": f"SEQUENCE_GAP_HOLD_EXPECTED_{expected_seq}_GOT_{head.sequence_no}",
                        }
                    )
                    return

                # Trust-aware admission check: update trust from observable event first
                if trust_aware:
                    ev_trust = self.trust_engine.update(head)
                    self.store.upsert_device_trust(ev_trust, last_sequence_no=head.sequence_no)
                    if ev_trust.quarantined or ev_trust.composite_trust < self.trust_engine.config.low_threshold:
                        # Quarantine instead of silently dropping!
                        q.popleft()
                        stats.quarantined += 1
                        stats.skipped += 1
                        self.store.update_event_status(head.event_id, "QUARANTINED")
                        self.store.add_quarantine_entry(
                            head, ev_trust.reason_codes, ev_trust.composite_trust
                        )
                        audit.append({"event_id": head.event_id, "action": "QUARANTINED_LOW_TRUST"})
                        device_offsets[dev_id] = head.sequence_no
                        continue

                # Check cross-device causal dependencies
                unmet = [dep for dep in head.depends_on if dep not in applied_ids]
                if not unmet:
                    prio = compute_priority(head, len(q))
                    heapq.heappush(
                        ready_heap,
                        (-prio, head.ingest_timestamp, head.device_id, head.sequence_no, head),
                    )
                    in_heap_devices.add(dev_id)
                else:
                    for dep in unmet:
                        waiting_on_dep[dep].add(dev_id)
                return

        # Seed initial ready heads across all devices
        for dev_id in list(per_device.keys()):
            try_enqueue_device_head(dev_id)

        # Drain ready heap, unlocking downstream causal dependents in O(deg)
        while ready_heap:
            if enforce_budget and (time.perf_counter() - t0) > self.replay_budget_seconds:
                while ready_heap:
                    _, _, dev_id, _, ev = heapq.heappop(ready_heap)
                    in_heap_devices.discard(dev_id)
                    if per_device[dev_id] and per_device[dev_id][0].event_id == ev.event_id:
                        per_device[dev_id].popleft()
                    stats.skipped += 1
                    self.store.update_event_status(ev.event_id, "SKIPPED_BUDGET")
                break

            _, _, dev_id, _, ev = heapq.heappop(ready_heap)
            in_heap_devices.discard(dev_id)
            q = per_device[dev_id]
            if not q or q[0].event_id != ev.event_id:
                continue
            q.popleft()

            ok, reason = apply_fn(ev)
            if ok:
                applied_ids.add(ev.event_id)
                device_offsets[ev.device_id] = ev.sequence_no
                stats.replayed += 1
                self.store.update_event_status(ev.event_id, "APPLIED", applied_at=time.time())
                audit.append({"event_id": ev.event_id, "action": f"REPLAYED:{reason}"})
            else:
                if "DUPLICATE" in reason or "STALE" in reason:
                    stats.duplicate_suppressed += 1
                    self.store.update_event_status(ev.event_id, "DUPLICATE_SUPPRESSED")
                else:
                    stats.skipped += 1
                    self.store.update_event_status(ev.event_id, f"SKIPPED:{reason}")
                audit.append({"event_id": ev.event_id, "action": reason})

            # Re-check this device's next head and ONLY devices explicitly waiting on ev.event_id
            try_enqueue_device_head(dev_id)
            for waiter_dev in list(waiting_on_dep.pop(ev.event_id, ())):
                if waiter_dev not in in_heap_devices and per_device[waiter_dev]:
                    try_enqueue_device_head(waiter_dev)

        # Any events still stuck due to unmet causal dependencies or sequence gaps
        for dev_id, q in per_device.items():
            for remaining in q:
                expected_seq = device_offsets.get(dev_id, 0) + 1
                if remaining.sequence_no > expected_seq:
                    stats.out_of_order_or_gap += 1
                else:
                    stats.skipped += 1
                    audit.append({"event_id": remaining.event_id, "action": "CAUSAL_DEP_UNMET"})

        elapsed_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)
        stats.replay_duration_ms = round(elapsed_ms, 4)
        stats.replay_throughput_eps = round(
            stats.replayed / max(1e-6, elapsed_ms / 1000.0), 2
        )
        return stats, audit
