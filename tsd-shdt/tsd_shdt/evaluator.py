"""Isolated ground-truth store and metric evaluator for TSD-SHDT.

Ground-truth labels live ONLY here (in a separate SQLite DB or memory structure)
and MUST NEVER be imported or queried by `trust_engine.py` or `OperationalStore`.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tsd_shdt.models import HiddenGroundTruthLabel


class GroundTruthStore:
    """Isolated store for hidden adversarial/fault ground truth (evaluator-only)."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hidden_ground_truth (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_tag TEXT NOT NULL,
                device_id TEXT NOT NULL,
                window_start REAL NOT NULL,
                window_end REAL NOT NULL,
                is_malicious INTEGER NOT NULL,
                attack_type TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT ''
            );
            """
        )
        self._conn.commit()

    def clear_tag(self, run_tag: str) -> None:
        self._conn.execute("DELETE FROM hidden_ground_truth WHERE run_tag = ?;", (run_tag,))
        self._conn.commit()

    def save_labels(self, run_tag: str, labels: Sequence[HiddenGroundTruthLabel]) -> None:
        self.clear_tag(run_tag)
        self._conn.executemany(
            """
            INSERT INTO hidden_ground_truth (
                run_tag, device_id, window_start, window_end, is_malicious, attack_type, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            [
                (
                    run_tag,
                    lbl.device_id,
                    lbl.window_start,
                    lbl.window_end,
                    1 if lbl.is_malicious else 0,
                    lbl.attack_type,
                    lbl.notes,
                )
                for lbl in labels
            ],
        )
        self._conn.commit()

    def get_labels(self, run_tag: str) -> List[HiddenGroundTruthLabel]:
        rows = self._conn.execute(
            "SELECT * FROM hidden_ground_truth WHERE run_tag = ?;", (run_tag,)
        ).fetchall()
        return [
            HiddenGroundTruthLabel(
                device_id=str(r["device_id"]),
                window_start=float(r["window_start"]),
                window_end=float(r["window_end"]),
                is_malicious=bool(r["is_malicious"]),
                attack_type=str(r["attack_type"]),
                notes=str(r["notes"]),
            )
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()


def safe_div(num: float, den: float) -> Optional[float]:
    if den is None or abs(den) <= 1e-12:
        return None
    return num / den


def compute_classification_metrics(
    predictions: Dict[str, bool],
    ground_truth: Sequence[HiddenGroundTruthLabel],
) -> Dict[str, Any]:
    """Compute TP, FP, TN, FN, precision, recall, F1, false_quarantine_rate at device level."""
    tp = fp = tn = fn = 0
    for lbl in ground_truth:
        pred_bad = bool(predictions.get(lbl.device_id, False))
        true_bad = bool(lbl.is_malicious)
        if pred_bad and true_bad:
            tp += 1
        elif pred_bad and not true_bad:
            fp += 1
        elif not pred_bad and not true_bad:
            tn += 1
        else:
            fn += 1

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = (
        safe_div(2.0 * precision * recall, precision + recall)
        if (precision is not None and recall is not None)
        else None
    )
    total_benign = tn + fp
    false_quarantine_rate = safe_div(fp, total_benign)

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
        "false_quarantine_rate": round(false_quarantine_rate, 6)
        if false_quarantine_rate is not None
        else None,
        "denominators": {
            "precision_den": tp + fp,
            "recall_den": tp + fn,
            "false_quarantine_den": total_benign,
        },
    }


def compute_detector_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    latencies_ms: Sequence[float],
    detection_delays_s: Sequence[float],
) -> Dict[str, Any]:
    """Compute binary anomaly detector precision, recall, F1, FPR, and timing."""
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yp == 1 and yt == 1:
            tp += 1
        elif yp == 1 and yt == 0:
            fp += 1
        elif yp == 0 and yt == 0:
            tn += 1
        else:
            fn += 1

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = (
        safe_div(2.0 * precision * recall, precision + recall)
        if (precision is not None and recall is not None)
        else None
    )
    fpr = safe_div(fp, fp + tn)
    avg_lat = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    avg_delay = (
        sum(detection_delays_s) / len(detection_delays_s) if detection_delays_s else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
        "fpr": round(fpr, 6) if fpr is not None else None,
        "avg_inference_latency_ms": round(avg_lat, 6),
        "avg_detection_delay_s": round(avg_delay, 6),
        "false_alarms": fp,
    }


def compute_availability_with_crosscheck(
    available_duration_s: float,
    observation_duration_s: float,
    failure_count: int,
    total_downtime_s: float,
    discrepancy_tolerance: float = 0.01,
) -> Dict[str, Any]:
    """Compute direct measured availability and cross-check with MTBF/(MTBF+MTTR).

    Both MTBF and MTTR are kept in SECONDS so units match strictly.
    Emits an explicit warning if measured vs formula availability diverge.
    """
    if observation_duration_s <= 0:
        return {
            "measured_availability": None,
            "formula_availability": None,
            "mtbf_s": None,
            "mttr_s": None,
            "unit": "seconds",
            "discrepancy_warning": "OBSERVATION_DURATION_ZERO",
        }

    measured = max(0.0, min(1.0, available_duration_s / observation_duration_s))

    if failure_count <= 0:
        return {
            "measured_availability": round(measured, 6),
            "measured_availability_pct": round(measured * 100.0, 4),
            "formula_availability": 1.0 if total_downtime_s <= 0 else round(measured, 6),
            "formula_availability_pct": 100.0 if total_downtime_s <= 0 else round(measured * 100.0, 4),
            "mtbf_s": None,
            "mttr_s": 0.0,
            "unit": "seconds",
            "discrepancy_warning": None,
        }

    mttr_s = total_downtime_s / float(failure_count)
    mtbf_s = available_duration_s / float(failure_count)
    denom = mtbf_s + mttr_s
    formula = (mtbf_s / denom) if denom > 0 else 0.0

    diff = abs(measured - formula)
    warning: Optional[str] = None
    if diff > discrepancy_tolerance:
        warning = (
            f"AVAILABILITY_DISCREPANCY: measured={measured:.6f} vs "
            f"MTBF/(MTBF+MTTR)={formula:.6f} (diff={diff:.6f})"
        )

    return {
        "measured_availability": round(measured, 6),
        "measured_availability_pct": round(measured * 100.0, 4),
        "formula_availability": round(formula, 6),
        "formula_availability_pct": round(formula * 100.0, 4),
        "mtbf_s": round(mtbf_s, 4),
        "mttr_s": round(mttr_s, 4),
        "unit": "seconds",
        "discrepancy_warning": warning,
    }
