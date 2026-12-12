import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  Database,
  Download,
  FlaskConical,
  GitBranch,
  RefreshCw,
  Settings,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import {
  apiFetch,
  fetchStaticExperimentBundle,
  getApiBase,
  setApiBase,
} from './api/client';
import { MetricBarChart } from './components/SvgCharts';
import { ExperimentResultsPayload, OverviewPayload } from './types/api';

type TabKey =
  | 'overview'
  | 'twin'
  | 'trust'
  | 'recovery'
  | 'experiments'
  | 'results'
  | 'logs';

const RECOVERY_STATES = [
  'NORMAL',
  'SUSPECTED',
  'ISOLATING',
  'CHECKPOINT_SELECT',
  'RESTORING',
  'REPLAYING',
  'VERIFYING',
  'DEGRADED',
  'RECOVERED',
  'FAILED',
];

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabKey>('overview');
  const [overview, setOverview] = useState<OverviewPayload | null>(null);
  const [twinData, setTwinData] = useState<any>(null);
  const [trustData, setTrustData] = useState<any>(null);
  const [recoveryData, setRecoveryData] = useState<any>(null);
  const [resultsData, setResultsData] = useState<ExperimentResultsPayload | null>(null);
  const [logsData, setLogsData] = useState<any[]>([]);
  const [evalMetrics, setEvalMetrics] = useState<any>(null);

  const [backendConnected, setBackendConnected] = useState<boolean>(false);
  const [apiUrlInput, setApiUrlInput] = useState<string>(() => getApiBase());
  const [showSettings, setShowSettings] = useState<boolean>(false);
  const [actionMsg, setActionMsg] = useState<string>('');
  const [busy, setBusy] = useState<boolean>(false);

  // Scenario & experiment controls
  const [simScenario, setSimScenario] = useState<string>('mixed_adversarial');
  const [simSeed, setSimSeed] = useState<number>(42);
  const [baselineMode, setBaselineMode] = useState<string>('A5');
  const [expSeeds, setExpSeeds] = useState<number>(10);
  const [expQuick, setExpQuick] = useState<boolean>(true);

  const refreshAll = useCallback(async () => {
    try {
      const ov = await apiFetch<OverviewPayload>('/api/overview');
      setOverview(ov);
      setBackendConnected(true);

      const [tw, tr, rc, res, lg, ev] = await Promise.allSettled([
        apiFetch<any>('/api/twin'),
        apiFetch<any>('/api/trust'),
        apiFetch<any>('/api/recovery'),
        apiFetch<ExperimentResultsPayload>('/api/experiments/results'),
        apiFetch<{ logs: any[] }>('/api/logs?limit=150'),
        apiFetch<any>('/api/evaluator/metrics?run_tag=live'),
      ]);
      if (tw.status === 'fulfilled') setTwinData(tw.value);
      if (tr.status === 'fulfilled') setTrustData(tr.value);
      if (rc.status === 'fulfilled') setRecoveryData(rc.value);
      if (res.status === 'fulfilled') setResultsData(res.value);
      if (lg.status === 'fulfilled') setLogsData(lg.value.logs || []);
      if (ev.status === 'fulfilled') setEvalMetrics(ev.value);
    } catch {
      setBackendConnected(false);
      // On static hosting (e.g. Netlify) without live backend, load genuine executed RESULTS bundle if present
      const staticBundle = await fetchStaticExperimentBundle();
      if (staticBundle) {
        setResultsData(staticBundle);
      }
    }
  }, []);

  useEffect(() => {
    refreshAll();
    const timer = window.setInterval(refreshAll, 2500);
    return () => window.clearInterval(timer);
  }, [refreshAll]);

  const injectScenario = async (action: string, extra: Record<string, any> = {}) => {
    setBusy(true);
    setActionMsg('');
    try {
      const res = await apiFetch<any>('/api/scenarios/inject', {
        method: 'POST',
        body: JSON.stringify({
          action,
          seed: simSeed,
          scenario: simScenario,
          baseline_mode: baselineMode,
          ...extra,
        }),
      });
      setActionMsg(`${action}: ${JSON.stringify(res)}`);
      await refreshAll();
    } catch (err: any) {
      setActionMsg(`Error (${action}): ${err?.message || String(err)}`);
    } finally {
      setBusy(false);
    }
  };

  const reviewQuarantine = async (quarantineId: number, decision: 'release' | 'reject') => {
    setBusy(true);
    try {
      await apiFetch(`/api/quarantine/${quarantineId}/${decision}`, {
        method: 'POST',
        body: JSON.stringify({ note: `Operator ${decision} from UI` }),
      });
      setActionMsg(`Quarantine #${quarantineId} -> ${decision.toUpperCase()}`);
      await refreshAll();
    } catch (err: any) {
      setActionMsg(`Error: ${err?.message}`);
    } finally {
      setBusy(false);
    }
  };

  const runExperiments = async () => {
    setBusy(true);
    try {
      const res = await apiFetch<any>('/api/experiments/run', {
        method: 'POST',
        body: JSON.stringify({ seeds: expSeeds, quick: expQuick }),
      });
      setActionMsg(`Experiment started: ${JSON.stringify(res)}`);
      await refreshAll();
    } catch (err: any) {
      setActionMsg(`Experiment error: ${err?.message}`);
    } finally {
      setBusy(false);
    }
  };

  const handleSaveApiUrl = () => {
    setApiBase(apiUrlInput);
    setShowSettings(false);
    refreshAll();
  };

  const downloadExport = (kind: string) => {
    const base = getApiBase();
    window.open(`${base}/api/export/${kind}`, '_blank');
  };

  const tabs: { key: TabKey; label: string; icon: React.ReactNode }[] = [
    { key: 'overview', label: 'Live Overview', icon: <Activity size={15} /> },
    { key: 'twin', label: 'Digital Twin', icon: <Cpu size={15} /> },
    { key: 'trust', label: 'Trust & Security', icon: <ShieldCheck size={15} /> },
    { key: 'recovery', label: 'Recovery Timeline', icon: <GitBranch size={15} /> },
    { key: 'experiments', label: 'Experiments', icon: <FlaskConical size={15} /> },
    { key: 'results', label: 'Results', icon: <Database size={15} /> },
    { key: 'logs', label: 'Logs & Export', icon: <Download size={15} /> },
  ];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <ShieldCheck size={24} color="#14b8a6" />
          <div>
            <div className="brand-title">TSD-SHDT Resilience Console</div>
            <div className="brand-sub">
              Trust-Aware Self-Dual Self-Healing Digital Twin Framework
            </div>
          </div>
        </div>
        <div className="btn-row" style={{ alignItems: 'center' }}>
          <span className={`badge ${backendConnected ? 'badge-ok' : 'badge-warn'}`}>
            {backendConnected ? 'Live Backend Connected' : 'Backend Disconnected (Static Results Mode)'}
          </span>
          {overview && (
            <span className="badge badge-teal">
              State: {overview.orchestrator_state} | Baseline: {overview.baseline_mode}
            </span>
          )}
          <button className="btn" onClick={refreshAll} title="Refresh now">
            <RefreshCw size={14} /> Refresh
          </button>
          <button className="btn" onClick={() => setShowSettings((s) => !s)}>
            <Settings size={14} /> Backend URL
          </button>
        </div>
      </header>

      {showSettings && (
        <div style={{ padding: '0.75rem 1.25rem', background: '#111827', borderBottom: '1px solid #273449' }}>
          <div className="btn-row" style={{ alignItems: 'center' }}>
            <span className="text-muted">Backend API URL (leave blank for Docker same-origin proxy, or enter ngrok/remote URL on Netlify):</span>
            <input
              className="input"
              style={{ minWidth: 320 }}
              placeholder="http://localhost:8000"
              value={apiUrlInput}
              onChange={(e) => setApiUrlInput(e.target.value)}
            />
            <button className="btn btn-primary" onClick={handleSaveApiUrl}>
              Save & Reconnect
            </button>
          </div>
        </div>
      )}

      <nav className="nav-tabs">
        {tabs.map((t) => (
          <button
            key={t.key}
            className={`tab-btn ${tab === t.key ? 'active' : ''}`}
            onClick={() => setTab(t.key)}
          >
            {t.icon}
            {t.label}
          </button>
        ))}
      </nav>

      <main className="main-content">
        {!backendConnected && (
          <div className="banner">
            <strong>Live Backend Not Connected:</strong> Start the local Docker stack via{' '}
            <span className="mono">docker compose up --build</span> (or configure a remote Backend API URL above).
            {resultsData?.status === 'AVAILABLE' &&
              ' Pre-executed experiment outputs from RESULTS/ are available in the Results tab.'}
          </div>
        )}

        {actionMsg && (
          <div className="banner" style={{ borderColor: 'rgba(20,184,166,0.5)', background: 'rgba(20,184,166,0.1)', color: '#ccfbf1' }}>
            <span className="mono">{actionMsg}</span>
          </div>
        )}

        {/* TAB 1: LIVE OVERVIEW */}
        {tab === 'overview' && (
          <div>
            <div className="grid-4">
              <div className="card">
                <div className="kpi-label">Worker Health & Readiness</div>
                <div className="kpi-val" style={{ color: overview?.worker.healthy ? '#4ade80' : '#f87171' }}>
                  {overview ? (overview.worker.healthy ? 'HEALTHY' : 'DOWN') : '—'}
                </div>
                <div className="kpi-sub">
                  Ready: {overview ? String(overview.worker.ready) : '—'} | Hc:{' '}
                  {overview ? overview.worker.health_score.toFixed(3) : '—'} | Restarts:{' '}
                  {overview?.worker.restart_count ?? '—'}
                </div>
              </div>

              <div className="card">
                <div className="kpi-label">Durable Ingress & Backlog</div>
                <div className="kpi-val">{overview?.ingress.ingested_count ?? '—'}</div>
                <div className="kpi-sub">
                  Pending Replay Backlog: <strong>{overview?.ingress.backlog_count ?? '—'}</strong>
                </div>
              </div>

              <div className="card">
                <div className="kpi-label">Trust Distribution</div>
                <div className="kpi-val">{overview?.trust_summary.device_count ?? '—'} devices</div>
                <div className="kpi-sub">
                  H:{overview?.trust_summary.bands.HIGH ?? 0} / M:{overview?.trust_summary.bands.MEDIUM ?? 0} / L:
                  {overview?.trust_summary.bands.LOW ?? 0} | Quarantined:{' '}
                  {overview?.trust_summary.quarantined_devices ?? 0}
                </div>
              </div>

              <div className="card">
                <div className="kpi-label">External Checkpoints</div>
                <div className="kpi-val">{overview?.checkpoints.checkpoint_count ?? '—'}</div>
                <div className="kpi-sub">
                  Avg Capture: {overview?.checkpoints.avg_capture_ms ?? 0} ms |{' '}
                  {overview?.checkpoints.estimated_storage_mb_per_hour ?? 0} MB/hr
                </div>
              </div>
            </div>

            <div className="grid-2 mt-4">
              <div className="card">
                <div className="card-title">
                  <span>Fault & Recovery Quick Controls</span>
                  <span className="badge badge-info">Allowlist: {overview?.allowlisted_containers.join(', ') || 'tsd-dt-worker'}</span>
                </div>
                <div className="btn-row mb-3">
                  <button className="btn btn-danger" disabled={!backendConnected || busy} onClick={() => injectScenario('kill_worker')}>
                    Stop/Kill DT Worker
                  </button>
                  <button className="btn btn-primary" disabled={!backendConnected || busy} onClick={() => injectScenario('trigger_recovery')}>
                    Execute Recovery Pipeline
                  </button>
                  <button className="btn" disabled={!backendConnected || busy} onClick={() => injectScenario('trigger_checkpoint')}>
                    Capture Checkpoint Now
                  </button>
                  <button className="btn" disabled={!backendConnected || busy} onClick={() => injectScenario('restart_worker')}>
                    Restart Worker Container
                  </button>
                </div>
                <div className="btn-row">
                  <button className="btn btn-warn" disabled={!backendConnected || busy} onClick={() => injectScenario('cpu_overload')}>
                    Inject CPU Overload
                  </button>
                  <button className="btn btn-warn" disabled={!backendConnected || busy} onClick={() => injectScenario('memory_pressure', { allocate_mb: 16 })}>
                    Inject Memory Pressure (16MB)
                  </button>
                  <button className="btn btn-warn" disabled={!backendConnected || busy} onClick={() => injectScenario('network_partition_on')}>
                    Simulate Partition
                  </button>
                  <button className="btn" disabled={!backendConnected || busy} onClick={() => injectScenario('reset_faults')}>
                    Clear Faults / Reset
                  </button>
                </div>
                <p className="text-muted mt-4">
                  Note: Simulated IoT publishers + real Mosquitto QoS 1 broker & Docker containers.{' '}
                  {overview?.criu_support.reason}
                </p>
              </div>

              <div className="card">
                <div className="card-title">Recent Recovery Runs</div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Run ID</th>
                        <th>Baseline</th>
                        <th>Final State</th>
                        <th>MTTR (s)</th>
                        <th>Ckpt RPO (s)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(overview?.recent_recoveries || []).length === 0 ? (
                        <tr><td colSpan={5} className="text-muted">No recovery runs recorded yet.</td></tr>
                      ) : (
                        overview!.recent_recoveries.map((r) => (
                          <tr key={r.run_id}>
                            <td className="mono">{r.run_id}</td>
                            <td>{r.baseline_mode}</td>
                            <td>
                              <span className={`badge ${r.final_state === 'FAILED' ? 'badge-danger' : 'badge-ok'}`}>
                                {r.final_state}
                              </span>
                            </td>
                            <td>{r.mttr_s !== null ? Number(r.mttr_s).toFixed(4) : '—'}</td>
                            <td>{r.rpo_checkpoint_s !== null ? Number(r.rpo_checkpoint_s).toFixed(2) : '—'}</td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: DIGITAL TWIN */}
        {tab === 'twin' && (
          <div>
            <div className="grid-4">
              <div className="card">
                <div className="kpi-label">Asset Health Index</div>
                <div className="kpi-val">{twinData?.worker_state?.asset_health_index?.toFixed(3) ?? '—'}</div>
                <div className="kpi-sub">Safety-critical controls strictly protected</div>
              </div>
              <div className="card">
                <div className="kpi-label">Mean Temperature (°C)</div>
                <div className="kpi-val">{twinData?.worker_state?.mean_temperature?.toFixed(2) ?? '—'}</div>
                <div className="kpi-sub">EMA virtual asset state</div>
              </div>
              <div className="card">
                <div className="kpi-label">Mean Vibration (mm/s)</div>
                <div className="kpi-val">{twinData?.worker_state?.mean_vibration?.toFixed(3) ?? '—'}</div>
                <div className="kpi-sub">Applied updates: {twinData?.worker_state?.total_applied ?? '—'}</div>
              </div>
              <div className="card">
                <div className="kpi-label">Graceful Degradation</div>
                <div className="kpi-val">Level {twinData?.worker_state?.degradation_level ?? 0}</div>
                <div className="kpi-sub">{twinData?.worker_state?.analytics_mode ?? 'FULL'}</div>
              </div>
            </div>

            <div className="card mt-4">
              <div className="card-title">
                <span>Virtual Device Twin States</span>
                <span className="badge badge-teal">{twinData?.ordering_policy || 'FIFO + Causal DAG'}</span>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Device ID</th>
                      <th>Offset (Seq)</th>
                      <th>Temp EMA (°C)</th>
                      <th>Vibration EMA</th>
                      <th>Pressure EMA</th>
                      <th>Updates</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(twinData?.worker_state?.device_states || {}).map(([devId, st]: [string, any]) => (
                      <tr key={devId}>
                        <td className="mono">{devId}</td>
                        <td>{twinData?.worker_state?.device_offsets?.[devId] ?? 0}</td>
                        <td>{Number(st.temperature_ema).toFixed(2)}</td>
                        <td>{Number(st.vibration_ema).toFixed(3)}</td>
                        <td>{Number(st.pressure_ema).toFixed(2)}</td>
                        <td>{st.update_count}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: TRUST & SECURITY */}
        {tab === 'trust' && (
          <div>
            {trustData && !trustData.config?.thresholds_calibrated && (
              <div className="banner">
                <strong>Uncalibrated Threshold Notice:</strong> {trustData.config?.calibration_note}
              </div>
            )}

            <div className="card mb-3">
              <div className="card-title">Adversarial Scenario & Attack Controls</div>
              <div className="btn-row" style={{ alignItems: 'center' }}>
                <select className="select" value={simScenario} onChange={(e) => setSimScenario(e.target.value)}>
                  <option value="mixed_adversarial">Mixed Adversarial</option>
                  <option value="collusion">Colluding Recommenders</option>
                  <option value="bad_mouthing">Bad-Mouthing Attack</option>
                  <option value="on_off">On-Off Oscillation</option>
                  <option value="compromised_high_trust">Compromised High-Trust Device</option>
                  <option value="replaying">Replay Attack (Stale Seq/ID)</option>
                  <option value="data_poisoning">Data Poisoning</option>
                  <option value="benign_only">Normal Benign Only</option>
                </select>
                <input
                  type="number"
                  className="input"
                  style={{ width: 90 }}
                  value={simSeed}
                  onChange={(e) => setSimSeed(Number(e.target.value))}
                  title="PRNG Seed"
                />
                <button className="btn btn-primary" disabled={!backendConnected || busy} onClick={() => injectScenario('configure_simulator')}>
                  Apply Simulator Scenario
                </button>
                <button className="btn btn-warn" disabled={!backendConnected || busy} onClick={() => injectScenario('inject_replay_attack')}>
                  Inject Stale Replay
                </button>
                <button className="btn btn-danger" disabled={!backendConnected || busy} onClick={() => injectScenario('inject_data_poisoning')}>
                  Inject Poisoned Payload
                </button>
              </div>
              {evalMetrics?.metrics && (
                <div className="mt-4 text-muted">
                  <strong>Isolated Ground-Truth Evaluator (Hidden from TrustEngine):</strong>{' '}
                  Precision: {evalMetrics.metrics.precision ?? 'N/A'} | Recall: {evalMetrics.metrics.recall ?? 'N/A'} | F1:{' '}
                  {evalMetrics.metrics.f1 ?? 'N/A'} | False-Quarantine Rate:{' '}
                  {evalMetrics.metrics.false_quarantine_rate ?? 'N/A'}
                </div>
              )}
            </div>

            <div className="grid-2">
              <div className="card">
                <div className="card-title">Device Trust Breakdown (Direct / Indirect / Contextual)</div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Device</th>
                        <th>Direct Td</th>
                        <th>Indirect Tid</th>
                        <th>Context Tc</th>
                        <th>Composite Teff</th>
                        <th>Band</th>
                        <th>Reason Codes</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(trustData?.devices || []).map((d: any) => {
                        const ev = trustData?.latest_evidence?.[d.device_id];
                        return (
                          <tr key={d.device_id}>
                            <td className="mono">{d.device_id}</td>
                            <td>{ev ? ev.direct_trust.toFixed(3) : '—'}</td>
                            <td>{ev && ev.indirect_trust !== null ? ev.indirect_trust.toFixed(3) : 'N/A'}</td>
                            <td>{ev ? ev.contextual_trust.toFixed(3) : '—'}</td>
                            <td><strong>{Number(d.trust_score).toFixed(3)}</strong></td>
                            <td>
                              <span className={`badge ${d.trust_band === 'HIGH' ? 'badge-ok' : d.trust_band === 'MEDIUM' ? 'badge-warn' : 'badge-danger'}`}>
                                {d.trust_band}
                              </span>
                            </td>
                            <td className="mono">{(ev?.reason_codes || []).slice(0, 3).join(', ')}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="card">
                <div className="card-title">
                  <span>Trust Quarantine Queue (Manual Review & Release)</span>
                  <ShieldAlert size={16} color="#f59e0b" />
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Device</th>
                        <th>Seq</th>
                        <th>Trust</th>
                        <th>Status</th>
                        <th>Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(trustData?.quarantine || []).length === 0 ? (
                        <tr><td colSpan={6} className="text-muted">No quarantined events.</td></tr>
                      ) : (
                        trustData.quarantine.map((q: any) => (
                          <tr key={q.quarantine_id}>
                            <td>#{q.quarantine_id}</td>
                            <td className="mono">{q.device_id}</td>
                            <td>{q.sequence_no}</td>
                            <td>{Number(q.trust_score).toFixed(3)}</td>
                            <td>
                              <span className={`badge ${q.status === 'HELD' ? 'badge-warn' : q.status === 'RELEASED' ? 'badge-ok' : 'badge-danger'}`}>
                                {q.status}
                              </span>
                            </td>
                            <td>
                              {q.status === 'HELD' && (
                                <div className="btn-row">
                                  <button className="btn btn-primary" disabled={busy} onClick={() => reviewQuarantine(q.quarantine_id, 'release')}>
                                    Release
                                  </button>
                                  <button className="btn btn-danger" disabled={busy} onClick={() => reviewQuarantine(q.quarantine_id, 'reject')}>
                                    Reject
                                  </button>
                                </div>
                              )}
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: RECOVERY TIMELINE */}
        {tab === 'recovery' && (
          <div>
            <div className="card mb-3">
              <div className="card-title">Orchestrator State Machine</div>
              <div className="state-flow">
                {RECOVERY_STATES.map((st) => (
                  <span
                    key={st}
                    className={`state-pill ${recoveryData?.state === st ? 'active' : ''}`}
                  >
                    {st}
                  </span>
                ))}
              </div>
              <div className="btn-row mt-4">
                <button className="btn" disabled={!backendConnected || busy} onClick={() => injectScenario('trigger_checkpoint')}>
                  Capture Checkpoint
                </button>
                <button className="btn btn-warn" disabled={!backendConnected || busy} onClick={() => injectScenario('corrupt_latest_checkpoint')}>
                  Corrupt Latest Checkpoint (Test Fallback)
                </button>
                <button className="btn btn-danger" disabled={!backendConnected || busy} onClick={() => injectScenario('long_outage')}>
                  Expire Retention Window (Long Outage)
                </button>
                <button className="btn btn-primary" disabled={!backendConnected || busy} onClick={() => injectScenario('trigger_recovery')}>
                  Run Restore + Replay + Verify
                </button>
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <div className="card-title">External Checkpoints (SHA-256 Checksummed)</div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Checkpoint ID</th>
                        <th>Size (B)</th>
                        <th>Capture (ms)</th>
                        <th>Valid</th>
                        <th>Checksum (prefix)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(recoveryData?.checkpoints || []).map((c: any) => (
                        <tr key={c.checkpoint_id}>
                          <td className="mono">{c.checkpoint_id}</td>
                          <td>{c.size_bytes}</td>
                          <td>{Number(c.capture_duration_ms).toFixed(2)}</td>
                          <td>
                            <span className={`badge ${c.valid ? 'badge-ok' : 'badge-danger'}`}>
                              {c.valid ? 'VALID' : 'CORRUPT'}
                            </span>
                          </td>
                          <td className="mono">{String(c.checksum).slice(0, 14)}…</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="card">
                <div className="card-title">State Machine Transition Audit Log</div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Run</th>
                        <th>From → To</th>
                        <th>Trigger</th>
                        <th>Outcome</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(recoveryData?.transitions || []).map((t: any, idx: number) => (
                        <tr key={idx}>
                          <td className="mono">{t.run_id}</td>
                          <td>{t.from_state} → <strong>{t.to_state}</strong></td>
                          <td className="mono">{t.trigger}</td>
                          <td className="mono">{t.outcome}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 5: EXPERIMENTS */}
        {tab === 'experiments' && (
          <div className="grid-2">
            <div className="card">
              <div className="card-title">Baseline & Ablation Mode Selector</div>
              <p className="text-muted">
                Switch active orchestrator baseline configuration for live fault injections:
              </p>
              <div className="btn-row">
                <select className="select" value={baselineMode} onChange={(e) => setBaselineMode(e.target.value)}>
                  <option value="A0">A0: Restart-Only Baseline</option>
                  <option value="A1">A1: Checkpoint + Restore Only</option>
                  <option value="A2">A2: Checkpoint + Durable Replay</option>
                  <option value="A3">A3: A2 + Trust-Aware Scheduling</option>
                  <option value="A4">A4: A3 + Container Micro-Healing</option>
                  <option value="A5">A5: Full TSD-SHDT (Degradation + Threshold Detector)</option>
                  <option value="SF_DTM_INSPIRED">SF-DTM-Inspired Reimplementation</option>
                </select>
                <button className="btn btn-primary" disabled={!backendConnected || busy} onClick={() => injectScenario('set_baseline')}>
                  Activate Baseline
                </button>
              </div>
            </div>

            <div className="card">
              <div className="card-title">Reproducible Paired Experiment Runner</div>
              <p className="text-muted">
                Executes paired seeds across A0–A5 + SF-DTM-inspired, threshold vs LSTM detector comparison,
                adversarial scenarios, checkpoint sensitivity, and statistical tests.
              </p>
              <div className="btn-row" style={{ alignItems: 'center' }}>
                <label className="text-muted">Seeds:</label>
                <input
                  type="number"
                  className="input"
                  style={{ width: 85 }}
                  min={1}
                  max={50}
                  value={expSeeds}
                  onChange={(e) => setExpSeeds(Number(e.target.value))}
                />
                <label className="text-muted" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <input type="checkbox" checked={expQuick} onChange={(e) => setExpQuick(e.target.checked)} />
                  Quick sweep
                </label>
                <button
                  className="btn btn-primary"
                  disabled={!backendConnected || busy || overview?.experiment_status.running}
                  onClick={runExperiments}
                >
                  {overview?.experiment_status.running ? 'Running...' : 'Run Experiment Suite'}
                </button>
              </div>
              <div className="mt-4 text-muted">
                Status: <strong>{overview?.experiment_status.progress || 'IDLE'}</strong> | CLI:{' '}
                <span className="mono">python3 -m experiments.run --config configs/default.json --seeds 30</span>
              </div>
            </div>
          </div>
        )}

        {/* TAB 6: RESULTS */}
        {tab === 'results' && (
          <div>
            {!resultsData || resultsData.status === 'NOT_RUN' ? (
              <div className="card">
                <div className="card-title">NOT RUN</div>
                <p className="text-muted">
                  {resultsData?.message ||
                    'No executed experiment results found. Run: python3 -m experiments.run --config configs/default.json --seeds 30'}
                </p>
              </div>
            ) : (
              <div>
                {resultsData.source_label && (
                  <div className="banner" style={{ borderColor: 'rgba(59,130,246,0.5)', background: 'rgba(59,130,246,0.1)', color: '#bfdbfe' }}>
                    Viewing: <strong>{resultsData.source_label}</strong>
                  </div>
                )}

                <div className="grid-2">
                  <div className="card">
                    <MetricBarChart
                      title="MTTR Across Baselines & Ablations (Mean ± 95% CI)"
                      yLabel="MTTR (seconds)"
                      unit="s"
                      data={Object.entries(resultsData.aggregates || {}).map(([k, v]) => ({
                        label: k,
                        value: v.mttr_s.mean,
                        ciLow: v.mttr_s.ci95_low,
                        ciHigh: v.mttr_s.ci95_high,
                        highlight: k === 'A5',
                      }))}
                    />
                  </div>

                  <div className="card">
                    <MetricBarChart
                      title="Mean Data Loss Events per Failure"
                      yLabel="Lost Events"
                      color="#ef4444"
                      data={Object.entries(resultsData.aggregates || {}).map(([k, v]) => ({
                        label: k,
                        value: v.data_loss_events.mean,
                        ciLow: v.data_loss_events.ci95_low,
                        ciHigh: v.data_loss_events.ci95_high,
                        highlight: k === 'A5',
                      }))}
                    />
                  </div>
                </div>

                <div className="card mt-4">
                  <div className="card-title">Aggregate Metrics (Mean, SD, 95% CI)</div>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Baseline</th>
                          <th>Seeds</th>
                          <th>MTTR (s)</th>
                          <th>Measured Avail (%)</th>
                          <th>Data Loss (events)</th>
                          <th>Replay Success</th>
                          <th>Trust F1</th>
                          <th>False Quarantine</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(resultsData.aggregates || {}).map(([k, v]) => (
                          <tr key={k}>
                            <td><strong>{k}</strong></td>
                            <td>{v.n_seeds}</td>
                            <td>{v.mttr_s.mean.toFixed(3)} ± {v.mttr_s.std.toFixed(3)}</td>
                            <td>{v.availability_pct.mean.toFixed(2)}%</td>
                            <td>{v.data_loss_events.mean.toFixed(2)}</td>
                            <td>{v.replay_success_rate?.n ? `${(v.replay_success_rate.mean * 100).toFixed(1)}%` : 'N/A'}</td>
                            <td>{v.trust_f1?.n ? v.trust_f1.mean.toFixed(3) : 'N/A'}</td>
                            <td>{v.false_quarantine_rate?.n ? `${(v.false_quarantine_rate.mean * 100).toFixed(1)}%` : 'N/A'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {resultsData.detector_comparison && (
                  <div className="card mt-4">
                    <div className="card-title">Threshold vs Optional LSTM Comparison (Identical Windows)</div>
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Detector</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>F1</th>
                            <th>FPR</th>
                            <th>Latency (ms)</th>
                            <th>Energy Est. (J)</th>
                            <th>Method</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(['threshold', 'lstm'] as const).map((dKey) => {
                            const m = resultsData.detector_comparison![dKey];
                            return (
                              <tr key={dKey}>
                                <td><strong>{dKey.toUpperCase()}</strong></td>
                                <td>{m.precision ?? 'N/A'}</td>
                                <td>{m.recall ?? 'N/A'}</td>
                                <td>{m.f1 ?? 'N/A'}</td>
                                <td>{m.fpr ?? 'N/A'}</td>
                                <td>{m.avg_inference_latency_ms}</td>
                                <td>{m.energy_joules}</td>
                                <td className="mono">{m.energy_method}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {resultsData.statistical_tests && resultsData.statistical_tests.length > 0 && (
                  <div className="card mt-4">
                    <div className="card-title">Paired Significance Tests (A5 vs Baselines, Holm-Bonferroni Adjusted)</div>
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Comparison</th>
                            <th>Paired t</th>
                            <th>Cohen's d</th>
                            <th>Wilcoxon W</th>
                            <th>Raw p</th>
                            <th>Holm-Adjusted p</th>
                          </tr>
                        </thead>
                        <tbody>
                          {resultsData.statistical_tests.map((st) => (
                            <tr key={st.comparison}>
                              <td>{st.comparison}</td>
                              <td>{st.paired_t.t_stat}</td>
                              <td>{st.paired_t.cohens_d}</td>
                              <td>{st.wilcoxon.w_stat}</td>
                              <td className="mono">{st.wilcoxon.p_value}</td>
                              <td className="mono"><strong>{st.holm_adjusted_p}</strong></td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* TAB 7: LOGS & EXPORT */}
        {tab === 'logs' && (
          <div>
            <div className="card mb-3">
              <div className="card-title">Downloadable Reproducible Artifacts</div>
              <div className="btn-row">
                <button className="btn btn-primary" disabled={!backendConnected} onClick={() => downloadExport('events_csv')}>
                  <Download size={14} /> Download Events CSV
                </button>
                <button className="btn btn-primary" disabled={!backendConnected} onClick={() => downloadExport('summary_csv')}>
                  <Download size={14} /> Download Aggregate Summary CSV
                </button>
                <button className="btn" disabled={!backendConnected} onClick={() => downloadExport('raw_runs_json')}>
                  <Download size={14} /> Download Raw Runs JSON
                </button>
                <button className="btn" disabled={!backendConnected} onClick={() => downloadExport('config')}>
                  <Download size={14} /> Download Experiment Config
                </button>
              </div>
            </div>

            <div className="card">
              <div className="card-title">System Audit Logs</div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Level</th>
                      <th>Component</th>
                      <th>Message</th>
                    </tr>
                  </thead>
                  <tbody>
                    {logsData.length === 0 ? (
                      <tr><td colSpan={4} className="text-muted">No logs loaded.</td></tr>
                    ) : (
                      logsData.map((lg) => (
                        <tr key={lg.id}>
                          <td className="mono">{new Date(lg.timestamp * 1000).toISOString()}</td>
                          <td>{lg.level}</td>
                          <td className="mono">{lg.component}</td>
                          <td>{lg.message}</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
};

export default App;
