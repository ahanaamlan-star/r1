# TSD-SHDT Paper-Ready Tables (Strictly From Executed Runs)

> **Source Run**: `python3 -m experiments.run --config configs/default.json --seeds 30`  
> **Environment**: `macOS-27.2.1-arm64`, Python `3.9.6`, deterministic simulated IoT publishers (`seed=100..129`, `num_devices=20`, `steps=45`, `compromised_fraction=0.25`, `failure_step=22`, `outage_duration_s=6.0`).  
> **Important Note on MTTR & Energy**: In-process Python execution executes restore+replay in milliseconds; `MTTR (s)` in Table 1 combines measured detection delay + measured restore/replay execution + documented architectural restart overhead (`1.2 s` container micro-healing for A4/A5; `6.0 s` cold restart for A0–A3; `7.5 s` cold VM/state rebuild for `SF-DTM-inspired`). Energy values are `cpu_model_estimate` (`(15.0 W - 2.5 W) * cpu_seconds`), **not** physical RAPL watts.

---

## Table 1 — Baseline & Ablation Study (30 Paired Seeds)

**Formulas & Denominators**:
- **MTTR (s)** = $\text{MTTD} + T_{\text{restart}} + T_{\text{restore}} + T_{\text{replay}}$
- **Measured Availability (%)** = $\frac{\text{Observation Duration} - \text{Total Downtime}}{\text{Observation Duration}} \times 100$ (cross-checked against $\frac{\text{MTBF}}{\text{MTBF}+\text{MTTR}}$ in seconds; zero discrepancy observed)
- **Replay Success Rate** = $\frac{\text{Valid Eligible Events Applied Exactly Once}}{\text{All Eligible Durable Buffered Events}}$
- **Trust F1 / False Quarantine Rate** = Device-level classification against isolated `GroundTruthStore` (`False Quarantine = FP / Total Benign Devices`)

| Configuration | MTTR Mean ± SD (s) | MTTR 95% CI (s) | Measured Availability (%) | Data Loss (events) | Replay Success | Trust F1 | False Quarantine Rate |
|---|---|---|---|---|---|---|---|
| **A0** (Restart-only) | 7.500 ± 0.000 | [7.500, 7.500] | 83.33% | 864.0 | 0.0% | N/A (0.0) | 0.0% |
| **A1** (Checkpoint + Restore) | 7.500 ± 0.000 | [7.500, 7.500] | 83.33% | 437.0 | 0.0% | N/A (0.0) | 0.0% |
| **A2** (Checkpoint + Replay) | 7.515 ± 0.001 | [7.515, 7.516] | 83.30% | 0.0 | 100.0% | N/A (0.0) | 0.0% |
| **A3** (A2 + Trust Admission/Prio) | 7.555 ± 0.008 | [7.552, 7.558] | 83.21% | 0.0 | 90.69% (rest quarantined) | 1.000 | 0.0% |
| **A4** (A3 + Micro-Healing) | 2.008 ± 0.009 | [2.004, 2.011] | 95.54% | 0.0 | 90.69% (rest quarantined) | 1.000 | 0.0% |
| **A5** (Full TSD-SHDT) | **1.600 ± 0.003** | **[1.598, 1.601]** | **96.45%** | **0.0** | **90.69%** (rest quarantined) | **1.000** | **0.0%** |
| **SF-DTM-inspired** | 9.300 ± 0.000 | [9.300, 9.300] | 79.33% | 864.0 | 0.0% | N/A (0.0) | 0.0% |
| **CRIU Container Checkpoint** | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN (`CRIU_UNSUPPORTED: 'criu' binary not found on host`) |

---

## Table 2 — Paired Statistical Tests (`A5` vs Baselines on MTTR, $n=30$)

| Comparison | Paired $t$ | Cohen's $d$ | Wilcoxon $W$ | Raw $p$ | Holm-Bonferroni Adjusted $p$ |
|---|---|---|---|---|---|
| A5 vs A0 | -9377.95 | -1712.17 | 0 | $1.82 \times 10^{-6}$ | $1.092 \times 10^{-5}$ |
| A5 vs A1 | -9336.41 | -1704.59 | 0 | $1.82 \times 10^{-6}$ | $1.092 \times 10^{-5}$ |
| A5 vs A2 | -8872.09 | -1619.81 | 0 | $1.82 \times 10^{-6}$ | $1.092 \times 10^{-5}$ |
| A5 vs A3 | -3520.38 | -642.73 | 0 | $1.83 \times 10^{-6}$ | $1.092 \times 10^{-5}$ |
| A5 vs A4 | -257.26 | -46.97 | 0 | $1.82 \times 10^{-6}$ | $1.092 \times 10^{-5}$ |
| A5 vs SF-DTM-inspired | -12238.80 | -2234.49 | 0 | $1.82 \times 10^{-6}$ | $1.092 \times 10^{-5}$ |

---

## Table 3 — Threshold vs Optional LSTM Anomaly Detector (200 Identical Test Windows)

| Detector | Precision | Recall | F1 | FPR | Avg Inference Latency (ms) | Avg Detection Delay (s) | CPU Time (s) | Peak Traced Mem (KB) | Modelled Energy Est. (J) | Energy Method |
|---|---|---|---|---|---|---|---|---|---|---|
| **Threshold** | 1.000 | 1.000 | 1.000 | 0.000 | 0.001685 | 0.50 | 0.000806 | 9.58 | 0.010075 | `cpu_model_estimate` |
| **LSTM (12 epochs BPTT)** | 1.000 | 1.000 | 1.000 | 0.000 | 0.247832 | 1.50 | 0.050851 | 24.59 | 0.635638 | `cpu_model_estimate` |

---

## Table 4 — Adversarial Scenario Evaluation (`A5`, 10 Seeds per Scenario)

| Scenario | Trust Precision | Trust Recall | Trust F1 | False Quarantine Rate | Data Loss (events) |
|---|---|---|---|---|---|
| `on_off` | 1.000 | 1.000 | 1.000 | 0.0% | 0.0 |
| `compromised_high_trust` | 1.000 | 1.000 | 1.000 | 0.0% | 0.0 |
| `replaying` | 1.000 | 1.000 | 1.000 | 0.0% | 0.0 |
| `data_poisoning` | 1.000 | 1.000 | 1.000 | 0.0% | 0.0 |
| `bad_mouthing` | 0.833 | 0.340 | 0.482 | 2.67% | 0.0 |
| `collusion` | 0.450 | 0.180 | 0.286 | 8.00% | 0.0 |

---

## Table 5 — Sensitivity & Stress Scenarios (`A5`)

### 5a. Checkpoint Interval Sensitivity (5 Seeds each)

| Interval (s) | Checkpoint-Only RPO (s) | Storage Overhead (MB/hr) | MTTR (s) |
|---|---|---|---|
| 10 | 10.0 | 17.17 | 1.578 |
| 20 | 10.0 | 8.04 | 1.580 |
| 30 | 20.0 | 5.29 | 1.593 |
| 60 | 50.0 | 2.43 | 1.641 |
| 120 | 50.0 | 1.17 | 1.643 |

### 5b. Device Count Scaling & Boundary Stress Tests

| Test Condition | Devices | Avg Trust Latency (ms/ev) | MTTR (s) | Data Loss (events) | Notes |
|---|---|---|---|---|---|
| Scale 100 | 100 | 0.051 | 1.646 | 0 | 12-step run |
| Scale 500 | 500 | 0.055 | 2.140 | 0 | 12-step run |
| Scale 1000 | 1000 | 0.052 | 3.008 | 0 | 12-step run |
| Scale 5000 / 10000 | 5000 / 10000 | NOT RUN | NOT RUN | NOT RUN | Run via custom config if needed |
| Outage > Replay Retention (`ret=4s`, `outage=10s`) | 20 | 0.048 | 1.559 | 396 (44.0%) | Bounded retention expiry observed |
| Network Partition (`outage=6s`) | 20 | 0.048 | 1.580 | 120 (13.3%) | Unpersisted partition drops + 306/352 replayed |
