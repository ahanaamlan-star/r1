"""Tests for evaluator metrics, availability cross-check, anomaly detectors, healer allowlist, and API."""

from __future__ import annotations

import unittest

from tsd_shdt.anomaly_detector import (
    LSTMComparisonDetector,
    ThresholdAnomalyDetector,
    generate_labelled_detector_traces,
)
from tsd_shdt.container_healer import ALLOWED_CONTAINERS, DockerSocketWorkerDriver, detect_criu_support
from tsd_shdt.evaluator import compute_availability_with_crosscheck, compute_classification_metrics
from tsd_shdt.models import HiddenGroundTruthLabel, ReplayStats
from tsd_shdt.stats import holm_bonferroni, paired_t_test, wilcoxon_signed_rank
from scripts.run_local_fallback import LocalFallbackRuntime


class TestEvaluatorAndSecurity(unittest.TestCase):
    def test_availability_crosscheck_units_and_discrepancy(self) -> None:
        # Consistent 100s observation, 1 failure, 5s downtime -> 95%
        res = compute_availability_with_crosscheck(
            available_duration_s=95.0,
            observation_duration_s=100.0,
            failure_count=1,
            total_downtime_s=5.0,
        )
        self.assertAlmostEqual(res["measured_availability"], 0.95, places=4)
        self.assertAlmostEqual(res["formula_availability"], 0.95, places=4)
        self.assertIsNone(res["discrepancy_warning"])

        # Deliberate mismatch (e.g. mismatched definitions) must trigger warning
        bad = compute_availability_with_crosscheck(
            available_duration_s=95.0,
            observation_duration_s=100.0,
            failure_count=1,
            total_downtime_s=25.0,
        )
        self.assertIsNotNone(bad["discrepancy_warning"])

    def test_zero_division_and_denominators(self) -> None:
        stats = ReplayStats(eligible=0, replayed=0)
        self.assertIsNone(stats.replay_success_rate)

        # Zero positive predictions / zero benign devices
        cls = compute_classification_metrics(
            predictions={"d1": False},
            ground_truth=[HiddenGroundTruthLabel("d1", 0.0, 10.0, True, "compromised")],
        )
        self.assertIsNone(cls["precision"])
        self.assertEqual(cls["recall"], 0.0)
        self.assertIsNone(cls["false_quarantine_rate"])

    def test_docker_driver_enforces_strict_allowlist(self) -> None:
        self.assertEqual(ALLOWED_CONTAINERS, frozenset({"tsd-dt-worker"}))
        with self.assertRaises(ValueError):
            DockerSocketWorkerDriver(container_name="arbitrary-host-container")
        # CRIU support detection never crashes
        criu = detect_criu_support()
        self.assertIn("supported", criu)
        self.assertIn("reason", criu)

    def test_threshold_and_lstm_detectors_end_to_end(self) -> None:
        seqs, labels, latest = generate_labelled_detector_traces(seed=11, n_windows=60, seq_len=5)
        lstm = LSTMComparisonDetector(seq_len=5, hidden_dim=6, seed=11)
        losses = lstm.fit(seqs[:40], labels[:40], epochs=6, lr=0.08)
        self.assertTrue(lstm.is_trained)
        self.assertEqual(len(losses), 6)

        thresh = ThresholdAnomalyDetector()
        s_th = thresh.evaluate(1.0, *latest[1])  # index 1 is anomaly
        s_ls = lstm.predict_window(1.0, [(x[0], x[1], x[2], x[2], 1.0 - x[3]) for x in seqs[1]])
        self.assertTrue(s_th.is_anomaly)
        self.assertGreaterEqual(s_ls.score, 0.0)
        self.assertLessEqual(s_ls.score, 1.0)

    def test_statistical_tests_and_holm_correction(self) -> None:
        a = [2.0, 2.1, 1.9, 2.2, 2.0, 2.3, 1.8, 2.1]
        b = [8.5, 8.2, 8.9, 8.1, 8.7, 8.4, 8.6, 8.3]
        t_res = paired_t_test(a, b)
        w_res = wilcoxon_signed_rank(a, b)
        self.assertLess(t_res["p_value"], 0.01)
        self.assertLess(w_res["p_value"], 0.05)
        adj = holm_bonferroni([0.001, 0.02, 0.40])
        self.assertEqual(len(adj), 3)
        self.assertGreaterEqual(adj[1], 0.02)

    def test_local_fallback_runtime_smoke(self) -> None:
        import tempfile, shutil
        tmp = tempfile.mkdtemp()
        try:
            rt = LocalFallbackRuntime(data_dir=tmp, results_dir=tmp)
            applied = rt.step_simulation(num_devices=6)
            self.assertGreater(applied, 0)
            self.assertGreater(rt.ingested, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
