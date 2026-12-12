"""Anomaly detection modules for TSD-SHDT.

1. ThresholdAnomalyDetector: transparent, sub-millisecond reactive detector over
   response-time deviation, error rate, CPU/memory pressure, and network stability.
2. LSTMComparisonDetector: optional lightweight pure-Python LSTM sequence classifier
   trained end-to-end on labelled trace windows for apples-to-apples comparison on
   precision, recall, F1, FPR, detection delay, CPU/memory, and estimated energy.
3. EnergyEstimator: reads Linux RAPL if available; otherwise uses an explicitly
   labelled CPU-time linear power model (never claims measured watts without RAPL).
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from tsd_shdt.models import AnomalySignal


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(50.0, x)))
    ex = math.exp(max(-50.0, x))
    return ex / (1.0 + ex)


def _tanh(x: float) -> float:
    return math.tanh(max(-20.0, min(20.0, x)))


@dataclass
class EnergyMeasurement:
    energy_joules: float
    method: str  # "rapl_sysfs" | "cpu_model_estimate"
    tdp_watts_assumed: float
    cpu_seconds: float
    note: str


class EnergyEstimator:
    """Reads host RAPL energy counter if present; otherwise reports an explicit CPU model estimate."""

    RAPL_PATH = "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"

    def __init__(self, assumed_tdp_watts: float = 15.0, idle_watts: float = 2.5) -> None:
        self.assumed_tdp_watts = assumed_tdp_watts
        self.idle_watts = idle_watts

    def read_rapl_uj(self) -> Optional[int]:
        try:
            if os.path.exists(self.RAPL_PATH):
                with open(self.RAPL_PATH, "r", encoding="utf-8") as f:
                    return int(f.read().strip())
        except Exception:
            return None
        return None

    def measure_or_estimate(
        self, cpu_seconds: float, wall_seconds: float, rapl_delta_uj: Optional[int] = None
    ) -> EnergyMeasurement:
        if rapl_delta_uj is not None and rapl_delta_uj > 0:
            return EnergyMeasurement(
                energy_joules=rapl_delta_uj / 1_000_000.0,
                method="rapl_sysfs",
                tdp_watts_assumed=0.0,
                cpu_seconds=cpu_seconds,
                note="Measured from host Linux intel-rapl sysfs energy_uj counter.",
            )
        # Explicit linear CPU-time power model: E = (P_idle * wall + (P_tdp - P_idle) * cpu_time)
        # Here we isolate incremental compute energy from CPU time so detector comparisons are fair:
        dynamic_watts = max(0.0, self.assumed_tdp_watts - self.idle_watts)
        est_joules = dynamic_watts * max(0.0, cpu_seconds)
        return EnergyMeasurement(
            energy_joules=round(est_joules, 8),
            method="cpu_model_estimate",
            tdp_watts_assumed=self.assumed_tdp_watts,
            cpu_seconds=round(cpu_seconds, 8),
            note=(
                f"Modelled CPU-time estimate (NOT measured watts): "
                f"(TDP {self.assumed_tdp_watts}W - idle {self.idle_watts}W) * cpu_seconds."
            ),
        )


@dataclass
class ThresholdConfig:
    rt_deviation_max: float = 0.55
    error_rate_max: float = 0.25
    cpu_util_max: float = 0.85
    mem_util_max: float = 0.88
    network_stability_min: float = 0.60


class ThresholdAnomalyDetector:
    """Transparent multi-metric reactive threshold detector."""

    def __init__(self, config: Optional[ThresholdConfig] = None) -> None:
        self.config = config or ThresholdConfig()

    def evaluate(
        self,
        timestamp: float,
        rt_deviation: float,
        error_rate: float,
        cpu_util: float,
        mem_util: float,
        network_stability: float,
    ) -> AnomalySignal:
        t0 = time.perf_counter()
        cfg = self.config
        reasons: List[str] = []

        if rt_deviation > cfg.rt_deviation_max:
            reasons.append("THRESHOLD_RT_DEVIATION")
        if error_rate > cfg.error_rate_max:
            reasons.append("THRESHOLD_ERROR_RATE")
        if cpu_util > cfg.cpu_util_max:
            reasons.append("THRESHOLD_CPU_OVERLOAD")
        if mem_util > cfg.mem_util_max:
            reasons.append("THRESHOLD_MEM_PRESSURE")
        if network_stability < cfg.network_stability_min:
            reasons.append("THRESHOLD_NETWORK_INSTABILITY")

        # Continuous normalized severity score in [0, 1+]
        ratios = [
            rt_deviation / max(1e-6, cfg.rt_deviation_max),
            error_rate / max(1e-6, cfg.error_rate_max),
            cpu_util / max(1e-6, cfg.cpu_util_max),
            mem_util / max(1e-6, cfg.mem_util_max),
            (1.0 - network_stability) / max(1e-6, 1.0 - cfg.network_stability_min),
        ]
        score = max(ratios)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return AnomalySignal(
            timestamp=timestamp,
            detector="threshold",
            is_anomaly=len(reasons) > 0,
            score=round(score, 6),
            threshold=1.0,
            cpu_util=cpu_util,
            mem_util=mem_util,
            rt_deviation=rt_deviation,
            error_rate=error_rate,
            network_stability=network_stability,
            latency_ms=round(elapsed_ms, 6),
            reason_codes=reasons,
        )


class LSTMComparisonDetector:
    """Optional pure-Python sequence LSTM anomaly classifier for baseline comparison.

    Architecture: input_dim=4 ([rt_deviation, error_rate, sys_pressure, 1-net_stab]),
    hidden_dim=6, single-layer LSTM with logistic output head trained via BPTT.
    """

    def __init__(
        self,
        seq_len: int = 5,
        hidden_dim: int = 6,
        seed: int = 42,
        threshold: float = 0.5,
    ) -> None:
        self.seq_len = seq_len
        self.input_dim = 4
        self.hidden_dim = hidden_dim
        self.threshold = threshold
        self.is_trained = False
        self.train_loss_history: List[float] = []

        rng = random.Random(seed)
        concat_dim = self.input_dim + self.hidden_dim
        scale = 0.25

        def rand_mat(rows: int, cols: int) -> List[List[float]]:
            return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]

        # Forget, input, candidate, output gates
        self.Wf = rand_mat(hidden_dim, concat_dim)
        self.Wi = rand_mat(hidden_dim, concat_dim)
        self.Wc = rand_mat(hidden_dim, concat_dim)
        self.Wo = rand_mat(hidden_dim, concat_dim)
        self.bf = [0.1] * hidden_dim
        self.bi = [0.0] * hidden_dim
        self.bc = [0.0] * hidden_dim
        self.bo = [0.0] * hidden_dim

        self.Wy = [rng.uniform(-scale, scale) for _ in range(hidden_dim)]
        self.by = 0.0

    @staticmethod
    def _matvec(M: List[List[float]], v: List[float], b: List[float]) -> List[float]:
        return [sum(row[j] * v[j] for j in range(len(v))) + b[i] for i, row in enumerate(M)]

    def _forward_seq(self, seq: Sequence[List[float]]) -> Tuple[float, List[Dict[str, List[float]]]]:
        H = self.hidden_dim
        h = [0.0] * H
        c = [0.0] * H
        caches: List[Dict[str, List[float]]] = []

        for x in seq:
            z = list(x) + h
            f_pre = self._matvec(self.Wf, z, self.bf)
            i_pre = self._matvec(self.Wi, z, self.bi)
            c_pre = self._matvec(self.Wc, z, self.bc)
            o_pre = self._matvec(self.Wo, z, self.bo)

            f = [_sigmoid(v) for v in f_pre]
            i_g = [_sigmoid(v) for v in i_pre]
            c_bar = [_tanh(v) for v in c_pre]
            o = [_sigmoid(v) for v in o_pre]

            c_next = [f[k] * c[k] + i_g[k] * c_bar[k] for k in range(H)]
            tanh_c = [_tanh(c_next[k]) for k in range(H)]
            h_next = [o[k] * tanh_c[k] for k in range(H)]

            caches.append(
                {
                    "z": z,
                    "f": f,
                    "i": i_g,
                    "c_bar": c_bar,
                    "o": o,
                    "c_prev": c,
                    "c_next": c_next,
                    "tanh_c": tanh_c,
                    "h_next": h_next,
                }
            )
            h, c = h_next, c_next

        logit = sum(self.Wy[k] * h[k] for k in range(H)) + self.by
        prob = _sigmoid(logit)
        return prob, caches

    def fit(
        self,
        sequences: Sequence[Sequence[List[float]]],
        labels: Sequence[int],
        epochs: int = 12,
        lr: float = 0.08,
    ) -> List[float]:
        """Train LSTM end-to-end with BPTT on labelled trace windows."""
        H = self.hidden_dim
        D = self.input_dim + H
        self.train_loss_history = []

        for _ in range(epochs):
            total_loss = 0.0
            for seq, y in zip(sequences, labels):
                prob, caches = self._forward_seq(seq)
                eps = 1e-9
                total_loss += -(
                    y * math.log(max(eps, prob)) + (1 - y) * math.log(max(eps, 1.0 - prob))
                )
                d_logit = prob - float(y)

                # Output layer gradients
                h_last = caches[-1]["h_next"]
                for k in range(H):
                    self.Wy[k] -= lr * d_logit * h_last[k]
                self.by -= lr * d_logit

                # BPTT through sequence
                dh_next = [d_logit * self.Wy[k] for k in range(H)]
                dc_next = [0.0] * H

                for t in reversed(range(len(caches))):
                    ca = caches[t]
                    dh = dh_next
                    do = [dh[k] * ca["tanh_c"][k] * ca["o"][k] * (1.0 - ca["o"][k]) for k in range(H)]
                    dc = [
                        dc_next[k] + dh[k] * ca["o"][k] * (1.0 - ca["tanh_c"][k] ** 2)
                        for k in range(H)
                    ]
                    df = [dc[k] * ca["c_prev"][k] * ca["f"][k] * (1.0 - ca["f"][k]) for k in range(H)]
                    di = [dc[k] * ca["c_bar"][k] * ca["i"][k] * (1.0 - ca["i"][k]) for k in range(H)]
                    dc_bar = [dc[k] * ca["i"][k] * (1.0 - ca["c_bar"][k] ** 2) for k in range(H)]

                    z = ca["z"]
                    dh_prev = [0.0] * H
                    for r in range(H):
                        for j in range(D):
                            if j >= self.input_dim:
                                h_idx = j - self.input_dim
                                dh_prev[h_idx] += (
                                    self.Wf[r][j] * df[r]
                                    + self.Wi[r][j] * di[r]
                                    + self.Wc[r][j] * dc_bar[r]
                                    + self.Wo[r][j] * do[r]
                                )
                            self.Wf[r][j] -= lr * df[r] * z[j]
                            self.Wi[r][j] -= lr * di[r] * z[j]
                            self.Wc[r][j] -= lr * dc_bar[r] * z[j]
                            self.Wo[r][j] -= lr * do[r] * z[j]
                        self.bf[r] -= lr * df[r]
                        self.bi[r] -= lr * di[r]
                        self.bc[r] -= lr * dc_bar[r]
                        self.bo[r] -= lr * do[r]

                    dh_next = [max(-5.0, min(5.0, v)) for v in dh_prev]
                    dc_next = [max(-5.0, min(5.0, dc[k] * ca["f"][k])) for k in range(H)]

            self.train_loss_history.append(total_loss / max(1, len(sequences)))

        self.is_trained = True
        return self.train_loss_history

    def predict_window(
        self,
        timestamp: float,
        window: Sequence[Tuple[float, float, float, float, float]],
    ) -> AnomalySignal:
        """Predict anomaly on window of (rt_dev, err_rate, cpu_util, mem_util, net_stab)."""
        t0 = time.perf_counter()
        seq = [
            [rt, err, max(cpu, mem), 1.0 - net]
            for rt, err, cpu, mem, net in window
        ]
        prob, _ = self._forward_seq(seq)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        last = window[-1]
        is_anom = prob >= self.threshold
        return AnomalySignal(
            timestamp=timestamp,
            detector="lstm",
            is_anomaly=is_anom,
            score=round(prob, 6),
            threshold=self.threshold,
            cpu_util=last[2],
            mem_util=last[3],
            rt_deviation=last[0],
            error_rate=last[1],
            network_stability=last[4],
            latency_ms=round(elapsed_ms, 6),
            reason_codes=["LSTM_SEQUENCE_ANOMALY"] if is_anom else [],
        )


def generate_labelled_detector_traces(
    seed: int = 42, n_windows: int = 240, seq_len: int = 5
) -> Tuple[List[List[List[float]]], List[int], List[Tuple[float, float, float, float, float]]]:
    """Generate synthetic labelled normal & anomaly traces for LSTM training/validation split."""
    rng = random.Random(seed)
    sequences: List[List[List[float]]] = []
    labels: List[int] = []
    latest_tuples: List[Tuple[float, float, float, float, float]] = []

    for idx in range(n_windows):
        is_anom = idx % 2 == 1
        seq: List[List[float]] = []
        last_t = (0.0, 0.0, 0.0, 0.0, 1.0)
        for step in range(seq_len):
            if not is_anom:
                rt = rng.uniform(0.02, 0.25)
                err = rng.uniform(0.0, 0.05)
                cpu = rng.uniform(0.15, 0.55)
                mem = rng.uniform(0.20, 0.55)
                net = rng.uniform(0.88, 1.0)
            else:
                # Ramp anomaly in last 2-3 steps
                ramp = 1.0 if step >= seq_len - 3 else 0.35
                rt = min(1.0, rng.uniform(0.45, 0.95) * ramp + 0.15)
                err = min(1.0, rng.uniform(0.20, 0.70) * ramp)
                cpu = min(1.0, rng.uniform(0.70, 0.98) * ramp + 0.20)
                mem = min(1.0, rng.uniform(0.65, 0.96) * ramp + 0.20)
                net = max(0.1, 1.0 - rng.uniform(0.30, 0.85) * ramp)
            seq.append([rt, err, max(cpu, mem), 1.0 - net])
            last_t = (rt, err, cpu, mem, net)
        sequences.append(seq)
        labels.append(1 if is_anom else 0)
        latest_tuples.append(last_t)

    return sequences, labels, latest_tuples
