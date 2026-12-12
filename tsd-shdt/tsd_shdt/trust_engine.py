"""Trust evaluation engine for TSD-SHDT.

Implements:
- Direct trust: exponentially time-decayed interaction success over a bounded window,
  blended with prior score via alpha.
- Indirect trust: weighted peer recommendations using prior-window recommender trust,
  capped per-recommender contribution, zero-denominator guard, and robust aggregation
  (trimmed mean / median / weighted mean) to resist bad-mouthing & collusion.
- Contextual trust: sigmoid of normalised response-time deviation, error rate, and
  network stability.
- Cold-start policy: unknown devices begin at neutral/low-confidence prior; absence
  of history is never treated as proof of trust.
- Ground-truth isolation: this module has zero imports or access to ground-truth labels.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

from tsd_shdt.models import (
    PeerRecommendation,
    TelemetryEvent,
    TrustBand,
    TrustConfig,
    TrustEvidence,
)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@dataclass
class InteractionRecord:
    timestamp: float
    success: float  # [0, 1]


class TrustEngine:
    """Computes explainable direct, indirect, contextual, and composite device trust."""

    def __init__(self, config: Optional[TrustConfig] = None) -> None:
        self.config = config or TrustConfig()
        # Bounded interaction history per device
        self._history: Dict[str, Deque[InteractionRecord]] = {}
        # Prior direct trust per device
        self._direct_prior: Dict[str, float] = {}
        # Prior-window composite trust (used for recommender weighting to break circularity)
        self._prior_composite: Dict[str, float] = {}
        # Current composite trust
        self._current_composite: Dict[str, float] = {}
        # Latest recommendations: subject_id -> {recommender_id: PeerRecommendation}
        self._recommendations: Dict[str, Dict[str, PeerRecommendation]] = {}
        # Latest evidence per device
        self._latest_evidence: Dict[str, TrustEvidence] = {}
        # Manual override / quarantine state
        self._quarantined: Dict[str, bool] = {}
        # Recommender integrity penalties (accumulated when a recommender diverges sharply from peer/direct consensus)
        self._recommender_penalty: Dict[str, float] = {}

    def set_quarantine(self, device_id: str, quarantined: bool) -> None:
        self._quarantined[device_id] = quarantined

    def is_quarantined(self, device_id: str) -> bool:
        return self._quarantined.get(device_id, False)

    def get_trust_score(self, device_id: str) -> float:
        return self._current_composite.get(device_id, self.config.cold_start_prior)

    def get_all_evidence(self) -> Dict[str, TrustEvidence]:
        return dict(self._latest_evidence)

    def advance_window(self) -> None:
        """Snapshot current composite trust as prior-window trust for recommender weights."""
        for dev_id, score in self._current_composite.items():
            self._prior_composite[dev_id] = score

    def submit_recommendation(self, rec: PeerRecommendation) -> None:
        if rec.recommender_id == rec.subject_id:
            return  # Ignore self-recommendations
        bucket = self._recommendations.setdefault(rec.subject_id, {})
        bucket[rec.recommender_id] = PeerRecommendation(
            recommender_id=rec.recommender_id,
            subject_id=rec.subject_id,
            score=_clamp01(rec.score),
            timestamp=rec.timestamp,
        )

    def evaluate_event_interaction(self, event: TelemetryEvent) -> Tuple[float, List[str]]:
        """Derive interaction success S_k in [0, 1] from observable telemetry quality only."""
        reasons: List[str] = []
        if not event.verify_hash():
            reasons.append("PAYLOAD_HASH_MISMATCH")
            return 0.0, reasons

        score = 1.0
        if event.error_flag:
            score -= 0.65
            reasons.append("DEVICE_ERROR_FLAG")

        rt_dev = max(0.0, event.response_time_ms - self.config.baseline_rt_ms) / max(
            1.0, self.config.max_rt_deviation_ms
        )
        if rt_dev > 0.5:
            reasons.append("HIGH_RESPONSE_DEVIATION")
        score -= 0.35 * _clamp01(rt_dev)

        # Domain range sanity check on observable numeric telemetry (not ground-truth labels)
        temp = event.payload.get("temperature")
        vib = event.payload.get("vibration")
        if isinstance(temp, (int, float)) and (temp < -40.0 or temp > 200.0):
            score -= 0.60
            reasons.append("OUT_OF_RANGE_TEMPERATURE")
        if isinstance(vib, (int, float)) and (vib < 0.0 or vib > 50.0):
            score -= 0.60
            reasons.append("OUT_OF_RANGE_VIBRATION")

        if event.network_stability < 0.5:
            reasons.append("LOW_NETWORK_STABILITY")

        return _clamp01(score), reasons

    def _compute_direct_trust(
        self, device_id: str, now_ts: float
    ) -> Tuple[float, int, bool, List[str]]:
        reasons: List[str] = []
        hist = self._history.get(device_id)
        if not hist:
            prior = self._direct_prior.get(device_id, self.config.cold_start_prior)
            reasons.append("COLD_START_PRIOR")
            return prior, 0, True, reasons

        num = 0.0
        den = 0.0
        for rec in hist:
            dt = max(0.0, now_ts - rec.timestamp)
            w = math.exp(-self.config.decay_lambda * dt)
            num += w * rec.success
            den += w

        if den <= 1e-12:
            window_avg = self.config.cold_start_prior
        else:
            window_avg = num / den

        prior = self._direct_prior.get(device_id, self.config.cold_start_prior)
        td = _clamp01(self.config.alpha * window_avg + (1.0 - self.config.alpha) * prior)

        # Detect on-off volatility: sharp drop in recent interactions compared to prior
        if len(hist) >= 6:
            recent = list(hist)[-3:]
            older = list(hist)[:-3]
            recent_avg = sum(r.success for r in recent) / len(recent)
            older_avg = sum(r.success for r in older) / len(older)
            if older_avg - recent_avg > 0.35:
                reasons.append("ON_OFF_VOLATILITY_DETECTED")
                # Penalize rapid betrayal / on-off oscillation
                td = _clamp01(td - 0.15 * (older_avg - recent_avg))

        cold_start = len(hist) < self.config.cold_start_min_interactions
        if cold_start:
            reasons.append("COLD_START_LOW_CONFIDENCE")

        return td, len(hist), cold_start, reasons

    def _compute_indirect_trust(
        self, device_id: str, now_ts: float
    ) -> Tuple[Optional[float], bool, int, Dict[str, float], List[str]]:
        reasons: List[str] = []
        recs_map = self._recommendations.get(device_id, {})
        if not recs_map:
            reasons.append("NO_PEER_RECOMMENDATIONS")
            return None, False, 0, {}, reasons

        # Filter stale recommendations (older than 10 minutes in event time)
        active_recs = [
            r for r in recs_map.values() if (now_ts - r.timestamp) <= 600.0
        ]
        if not active_recs:
            reasons.append("STALE_PEER_RECOMMENDATIONS")
            return None, False, 0, {}, reasons

        # Gather prior-window recommender trust weights (never same-window circular)
        raw_pairs: List[Tuple[str, float, float]] = []
        for rec in active_recs:
            # Cold-start recommenders get conservative weight (half of prior)
            rec_trust = self._prior_composite.get(
                rec.recommender_id, self.config.cold_start_prior * 0.5
            )
            if rec_trust < self.config.low_threshold:
                # Ignore recommendations from quarantined/low-trust recommenders
                continue
            raw_pairs.append((rec.recommender_id, rec.score, max(0.0, rec_trust)))

        total_w = sum(w for _, _, w in raw_pairs)
        if not raw_pairs or total_w <= 1e-12:
            reasons.append("INDIRECT_ZERO_DENOMINATOR_UNAVAILABLE")
            return None, False, len(active_recs), {}, reasons

        # Cap single recommender's share to limit collusion / bad-mouthing domination
        cap = self.config.max_recommender_share
        shares: Dict[str, float] = {rid: w / total_w for rid, _, w in raw_pairs}
        if len(raw_pairs) > 1 and any(s > cap for s in shares.values()):
            capped = {rid: min(s, cap) for rid, s in shares.items()}
            capped_sum = sum(capped.values())
            if capped_sum > 1e-12:
                shares = {rid: v / capped_sum for rid, v in capped.items()}
                reasons.append("RECOMMENDER_SHARE_CAPPED")

        # Optional robust aggregation to resist bad-mouthing / colluding minorities
        mode = self.config.robust_aggregation
        scores_sorted = sorted(
            [(rid, score, shares[rid]) for rid, score, _ in raw_pairs],
            key=lambda x: x[1],
        )

        if mode == "median" and len(scores_sorted) >= 3:
            # Weighted median
            cum = 0.0
            tid = scores_sorted[-1][1]
            for _, sc, sh in scores_sorted:
                cum += sh
                if cum >= 0.5:
                    tid = sc
                    break
            reasons.append("ROBUST_MEDIAN_AGGREGATION")
        elif mode == "trimmed_mean" and len(scores_sorted) >= 4:
            k = max(1, int(math.floor(len(scores_sorted) * self.config.trim_fraction)))
            if 2 * k < len(scores_sorted):
                trimmed = scores_sorted[k : len(scores_sorted) - k]
                trimmed_w = sum(sh for _, _, sh in trimmed)
                if trimmed_w > 1e-12:
                    tid = sum(sc * sh for _, sc, sh in trimmed) / trimmed_w
                    reasons.append("COLLUSION_ROBUST_TRIM")
                else:
                    tid = sum(sc * sh for _, sc, sh in scores_sorted)
            else:
                tid = sum(sc * sh for _, sc, sh in scores_sorted)
        else:
            tid = sum(sc * sh for _, sc, sh in scores_sorted)

        # Evaluate recommender honesty consistency against robust peer consensus
        if len(scores_sorted) >= 3:
            for rid, sc, _ in scores_sorted:
                prev_pen = self._recommender_penalty.get(rid, 0.0)
                if abs(sc - tid) >= 0.55:
                    self._recommender_penalty[rid] = min(0.75, prev_pen + 0.10)
                elif abs(sc - tid) <= 0.25 and prev_pen > 0.0:
                    self._recommender_penalty[rid] = max(0.0, prev_pen - 0.05)

        return _clamp01(tid), True, len(raw_pairs), shares, reasons

    def _compute_contextual_trust(
        self, rt_deviation: float, error_rate: float, network_stability: float
    ) -> Tuple[float, List[str]]:
        cfg = self.config
        rt_norm = _clamp01(rt_deviation)
        err_norm = _clamp01(error_rate)
        net_norm = _clamp01(network_stability)

        linear = (
            cfg.beta_rt * (1.0 - rt_norm)
            + cfg.beta_err * (1.0 - err_norm)
            + cfg.beta_net * net_norm
            - cfg.theta_context
        )
        z = cfg.gamma_sigmoid * linear
        # Numerically stable sigmoid
        if z >= 0:
            tc = 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            tc = ez / (1.0 + ez)

        reasons: List[str] = []
        if tc < cfg.low_threshold:
            reasons.append("CONTEXTUAL_DEGRADATION")
        return _clamp01(tc), reasons

    def update(self, event: TelemetryEvent) -> TrustEvidence:
        """Process an observable telemetry event and return explainable TrustEvidence."""
        now_ts = event.ingest_timestamp
        success, interaction_reasons = self.evaluate_event_interaction(event)

        hist = self._history.setdefault(
            event.device_id, deque(maxlen=self.config.history_window)
        )
        hist.append(InteractionRecord(timestamp=now_ts, success=success))

        # Compute prior direct before updating
        td, count, cold_start, direct_reasons = self._compute_direct_trust(
            event.device_id, now_ts
        )
        self._direct_prior[event.device_id] = td

        # Snapshot prior-window composite if absent
        if event.device_id not in self._prior_composite:
            self._prior_composite[event.device_id] = self.config.cold_start_prior

        tid, ind_avail, rec_count, shares, indirect_reasons = self._compute_indirect_trust(
            event.device_id, now_ts
        )

        rt_dev = _clamp01(
            max(0.0, event.response_time_ms - self.config.baseline_rt_ms)
            / max(1.0, self.config.max_rt_deviation_ms)
        )
        err_rate = 1.0 if event.error_flag else (
            sum(1 for r in hist if r.success < 0.5) / max(1, len(hist))
        )
        tc, ctx_reasons = self._compute_contextual_trust(
            rt_dev, err_rate, event.network_stability
        )

        # Combine components; renormalize weights if indirect trust is unavailable
        cfg = self.config
        if ind_avail and tid is not None:
            w1, w2, w3 = cfg.omega_direct, cfg.omega_indirect, cfg.omega_context
            wsum = max(1e-12, w1 + w2 + w3)
            w1, w2, w3 = w1 / wsum, w2 / wsum, w3 / wsum
            teff = _clamp01(w1 * td + w2 * tid + w3 * tc)
            eff_weights = {"direct": w1, "indirect": w2, "contextual": w3}
        else:
            w1, w3 = cfg.omega_direct, cfg.omega_context
            wsum = max(1e-12, w1 + w3)
            w1, w3 = w1 / wsum, w3 / wsum
            teff = _clamp01(w1 * td + w3 * tc)
            eff_weights = {"direct": w1, "indirect": 0.0, "contextual": w3}

        # Cold-start dampening: don't immediately elevate unknown device above medium prior
        if cold_start:
            confidence = count / float(max(1, cfg.cold_start_min_interactions))
            teff = _clamp01(
                confidence * teff + (1.0 - confidence) * cfg.cold_start_prior
            )
        else:
            confidence = 1.0

        # Apply recommender-integrity penalty if device repeatedly submits divergent peer smears/collusion
        rec_pen = self._recommender_penalty.get(event.device_id, 0.0)
        if rec_pen >= 0.35:
            teff = _clamp01(teff - rec_pen)
            direct_reasons.append("DIVERGENT_RECOMMENDER_PENALTY")

        # Band classification
        if teff >= cfg.high_threshold:
            band = TrustBand.HIGH
        elif teff >= cfg.low_threshold:
            band = TrustBand.MEDIUM
        else:
            band = TrustBand.LOW

        reason_codes = list(
            dict.fromkeys(interaction_reasons + direct_reasons + indirect_reasons + ctx_reasons)
        )

        quarantined = self._quarantined.get(event.device_id, False)
        if band == TrustBand.LOW:
            quarantined = True
            self._quarantined[event.device_id] = True
            reason_codes.append("QUARANTINED_LOW_TRUST")
        elif quarantined and band == TrustBand.HIGH and not cold_start:
            # Keep quarantine sticky until manual review OR explicit policy release,
            # unless not previously manually held; here we leave manual release explicit
            reason_codes.append("QUARANTINE_ACTIVE_PENDING_REVIEW")

        self._current_composite[event.device_id] = teff
        # Periodically refresh prior composite after window steps
        if count % max(1, cfg.cold_start_min_interactions) == 0:
            self._prior_composite[event.device_id] = teff

        evidence = TrustEvidence(
            device_id=event.device_id,
            timestamp=now_ts,
            direct_trust=round(td, 6),
            indirect_trust=round(tid, 6) if tid is not None else None,
            indirect_available=ind_avail,
            contextual_trust=round(tc, 6),
            composite_trust=round(teff, 6),
            trust_band=band,
            quarantined=quarantined,
            cold_start=cold_start,
            confidence=round(confidence, 4),
            interaction_count=count,
            recommender_count=rec_count,
            effective_weights={k: round(v, 4) for k, v in eff_weights.items()},
            recommender_shares={k: round(v, 4) for k, v in shares.items()},
            reason_codes=reason_codes,
            details={
                "interaction_success": round(success, 4),
                "rt_deviation_norm": round(rt_dev, 4),
                "error_rate_est": round(err_rate, 4),
                "network_stability": round(event.network_stability, 4),
                "thresholds_calibrated": cfg.thresholds_calibrated,
            },
        )
        self._latest_evidence[event.device_id] = evidence
        return evidence
