export interface OverviewPayload {
  timestamp: number;
  orchestrator_state: string;
  baseline_mode: string;
  worker: {
    healthy: boolean;
    ready: boolean;
    health_score: number;
    cpu_util: number;
    mem_util: number;
    degradation_level: number;
    analytics_mode: string;
    restart_count: number;
    total_applied: number;
    asset_health_index: number;
    mean_temperature: number;
    mean_vibration: number;
  };
  ingress: {
    ingested_count: number;
    backlog_count: number;
    event_counts: Record<string, number>;
  };
  trust_summary: {
    device_count: number;
    bands: Record<string, number>;
    quarantined_devices: number;
    thresholds_calibrated: boolean;
    calibration_note: string;
    high_threshold: number;
    low_threshold: number;
  };
  checkpoints: {
    checkpoint_count: number;
    interval_seconds: number;
    avg_size_bytes: number;
    avg_capture_ms: number;
    avg_restore_ms: number;
    estimated_storage_mb_per_hour: number;
  };
  recent_recoveries: any[];
  recent_anomalies: any[];
  allowlisted_containers: string[];
  criu_support: { supported: boolean; reason: string };
  experiment_status: { running: boolean; progress: string };
}

export interface StatSummary {
  n: number;
  mean: number;
  std: number;
  median: number;
  ci95_low: number;
  ci95_high: number;
}

export interface ExperimentResultsPayload {
  status: 'AVAILABLE' | 'NOT_RUN';
  message?: string;
  source_label?: string;
  aggregates?: Record<string, Record<string, StatSummary> & { baseline: string; n_seeds: number }>;
  statistical_tests?: Array<{
    comparison: string;
    metric: string;
    paired_t: { t_stat: number; p_value: number; cohens_d: number };
    wilcoxon: { w_stat: number; p_value: number; rank_biserial: number };
    holm_adjusted_p: number;
  }>;
  detector_comparison?: {
    test_window_count: number;
    lstm_train_epochs: number;
    lstm_final_train_loss: number;
    threshold: Record<string, any>;
    lstm: Record<string, any>;
  };
  adversarial_scenarios?: Record<string, any>;
  sensitivity?: {
    checkpoint_interval_sensitivity: Array<any>;
    device_count_scaling: Array<any>;
    outage_exceeding_retention: Record<string, any>;
    network_partition: Record<string, any>;
  };
  environment?: Record<string, any>;
}
