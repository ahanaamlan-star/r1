"""Unit tests for TrustEngine equations, bounds, cold start, and attack resistance."""

from __future__ import annotations

import ast
import inspect
import unittest

from tsd_shdt.models import PeerRecommendation, TelemetryEvent, TrustBand, TrustConfig, canonical_payload_hash
from tsd_shdt.simulator import build_device_roster, generate_workload
from tsd_shdt.trust_engine import TrustEngine
import tsd_shdt.trust_engine as trust_module


def make_event(
    device_id: str,
    seq: int,
    ts: float,
    temp: float = 45.0,
    vib: float = 1.4,
    rt_ms: float = 18.0,
    err: bool = False,
    net: float = 0.98,
    tamper_hash: bool = False,
) -> TelemetryEvent:
    payload = {"temperature": temp, "vibration": vib, "pressure": 101.3}
    h = "deadbeef" if tamper_hash else canonical_payload_hash(payload)
    return TelemetryEvent(
        event_id=f"ev_{device_id}_{seq}",
        device_id=device_id,
        sequence_no=seq,
        event_timestamp=ts,
        ingest_timestamp=ts,
        schema_version="1.0",
        payload=payload,
        payload_hash=h,
        response_time_ms=rt_ms,
        error_flag=err,
        network_stability=net,
    )


class TestTrustEngine(unittest.TestCase):
    def test_cold_start_and_bounds(self) -> None:
        eng = TrustEngine(TrustConfig())
        # Unknown device starts at neutral prior, not high trust
        self.assertEqual(eng.get_trust_score("unknown-dev"), 0.50)

        ev = make_event("dev-1", 1, 100.0)
        res = eng.update(ev)
        self.assertTrue(res.cold_start)
        self.assertIn("COLD_START_LOW_CONFIDENCE", res.reason_codes)
        self.assertIn("NO_PEER_RECOMMENDATIONS", res.reason_codes)
        self.assertFalse(res.indirect_available)
        self.assertIsNone(res.indirect_trust)
        # Missing peer recommendations renormalizes direct + contextual weights
        self.assertAlmostEqual(
            res.effective_weights["direct"] + res.effective_weights["contextual"], 1.0, places=3
        )
        self.assertGreaterEqual(res.composite_trust, 0.0)
        self.assertLessEqual(res.composite_trust, 1.0)
        self.assertLess(res.composite_trust, 0.70)  # Single good sample must not jump to HIGH

    def test_zero_denominator_indirect_graceful(self) -> None:
        eng = TrustEngine(TrustConfig())
        # Low-trust recommender should be filtered, leaving zero total weight
        eng._prior_composite["bad-rec"] = 0.10
        eng.submit_recommendation(PeerRecommendation("bad-rec", "dev-2", 0.05, 100.0))
        res = eng.update(make_event("dev-2", 1, 101.0))
        self.assertFalse(res.indirect_available)
        self.assertIsNone(res.indirect_trust)
        self.assertIn("INDIRECT_ZERO_DENOMINATOR_UNAVAILABLE", res.reason_codes)

    def test_recommender_cap_and_collusion_bad_mouthing_resistance(self) -> None:
        cfg = TrustConfig(max_recommender_share=0.30, robust_aggregation="trimmed_mean")
        eng = TrustEngine(cfg)
        # 5 honest recommenders + 2 colluding/bad-mouthing recommenders
        for i in range(1, 6):
            rid = f"honest-{i}"
            eng._prior_composite[rid] = 0.85
            eng.submit_recommendation(PeerRecommendation(rid, "target-good", 0.90, 200.0))
        for j in range(1, 3):
            rid = f"mal-{j}"
            eng._prior_composite[rid] = 0.75
            eng.submit_recommendation(PeerRecommendation(rid, "target-good", 0.02, 200.0))

        # Warm up target-good with benign telemetry
        res = None
        for seq in range(1, 8):
            res = eng.update(make_event("target-good", seq, 200.0 + seq))
        assert res is not None
        self.assertTrue(res.indirect_available)
        # Trimmed mean keeps indirect_trust in HIGH band (>= 0.70) despite 2/7 colluding bad-mouthers
        self.assertGreater(res.indirect_trust or 0.0, 0.70)
        self.assertLessEqual(max(res.recommender_shares.values()), 0.45)
        self.assertNotEqual(res.trust_band, TrustBand.LOW)

        # Verify trimmed_mean outperforms untrimmed weighted_mean under bad-mouthing
        eng_untrimmed = TrustEngine(TrustConfig(max_recommender_share=0.30, robust_aggregation="weighted_mean"))
        for i in range(1, 6):
            eng_untrimmed._prior_composite[f"honest-{i}"] = 0.85
            eng_untrimmed.submit_recommendation(PeerRecommendation(f"honest-{i}", "target-good", 0.90, 200.0))
        for j in range(1, 3):
            eng_untrimmed._prior_composite[f"mal-{j}"] = 0.75
            eng_untrimmed.submit_recommendation(PeerRecommendation(f"mal-{j}", "target-good", 0.02, 200.0))
        res_untrimmed = eng_untrimmed.update(make_event("target-good", 1, 201.0))
        self.assertGreater(res.indirect_trust or 0.0, res_untrimmed.indirect_trust or 0.0)

    def test_on_off_and_compromised_high_trust(self) -> None:
        eng = TrustEngine(TrustConfig())
        # Build high trust first
        for s in range(1, 10):
            ev = eng.update(make_event("dev-flip", s, 100.0 + s))
        self.assertGreater(ev.composite_trust, 0.65)

        # Now compromise device with high latency, errors, and poisoned range
        for s in range(10, 18):
            ev = eng.update(
                make_event("dev-flip", s, 100.0 + s, temp=320.0, vib=80.0, rt_ms=210.0, err=True, net=0.25)
            )
        self.assertTrue(ev.quarantined)
        self.assertEqual(ev.trust_band, TrustBand.LOW)
        self.assertIn("QUARANTINED_LOW_TRUST", ev.reason_codes)

    def test_ground_truth_isolation_from_trust_engine(self) -> None:
        """Verify TrustEngine module never imports or references GroundTruthStore or hidden labels."""
        src = inspect.getsource(trust_module)
        tree = ast.parse(src)
        imported_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_names.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                imported_names.add(node.module or "")
        for bad in ("evaluator", "GroundTruthStore", "hidden_ground_truth", "HiddenGroundTruthLabel"):
            self.assertNotIn(bad, imported_names)
            self.assertNotIn(bad, src)

    def test_full_adversarial_workload_separation(self) -> None:
        profiles = build_device_roster(12, seed=77, scenario="collusion", total_steps=30)
        events, recs, truth = generate_workload(seed=77, profiles=profiles, steps=30)
        eng = TrustEngine(TrustConfig())
        for rc in recs:
            eng.submit_recommendation(rc)
        for ev in events:
            eng.update(ev)
        mal_ids = {t.device_id for t in truth if t.is_malicious}
        benign_ids = {t.device_id for t in truth if not t.is_malicious}
        avg_mal = sum(eng.get_trust_score(d) for d in mal_ids) / len(mal_ids)
        avg_ben = sum(eng.get_trust_score(d) for d in benign_ids) / len(benign_ids)
        self.assertGreater(avg_ben, avg_mal)


if __name__ == "__main__":
    unittest.main()
