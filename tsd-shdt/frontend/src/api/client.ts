const STORAGE_KEY = 'tsd_shdt_api_base';

export function getApiBase(): string {
  const saved = typeof window !== 'undefined' ? window.localStorage.getItem(STORAGE_KEY) : null;
  if (saved !== null && saved.trim() !== '') {
    return saved.replace(/\/$/, '');
  }
  const envUrl = import.meta.env.VITE_API_URL as string | undefined;
  if (envUrl && envUrl.trim() !== '') {
    return envUrl.replace(/\/$/, '');
  }
  // Empty string uses same-origin `/api/...` (Docker Nginx proxy or Vite proxy)
  return '';
}

export function setApiBase(url: string): void {
  if (typeof window !== 'undefined') {
    const cleaned = url.trim().replace(/\/$/, '');
    if (!cleaned) {
      window.localStorage.removeItem(STORAGE_KEY);
    } else {
      window.localStorage.setItem(STORAGE_KEY, cleaned);
    }
  }
}

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const base = getApiBase();
  const res = await fetch(`${base}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`HTTP ${res.status}: ${txt}`);
  }
  return (await res.json()) as T;
}

/**
 * Loads pre-executed static RESULTS/*.json bundle packaged in `public/results/`
 * when viewing the dashboard on static hosting (e.g. Netlify) without a live backend.
 */
export async function fetchStaticExperimentBundle(): Promise<any | null> {
  try {
    const aggRes = await fetch('/results/summary_aggregate.json');
    if (!aggRes.ok) return null;
    const aggregates = await aggRes.json();
    const [statRes, detRes, advRes, sensRes, envRes] = await Promise.all([
      fetch('/results/statistical_tests.json'),
      fetch('/results/detector_comparison.json'),
      fetch('/results/adversarial_scenarios.json'),
      fetch('/results/sensitivity_results.json'),
      fetch('/results/environment_versions.json'),
    ]);
    return {
      status: 'AVAILABLE',
      source_label: 'Bundled Executed Experiment Artifacts (Static RESULTS/)',
      aggregates,
      statistical_tests: statRes.ok ? await statRes.json() : [],
      detector_comparison: detRes.ok ? await detRes.json() : undefined,
      adversarial_scenarios: advRes.ok ? await advRes.json() : undefined,
      sensitivity: sensRes.ok ? await sensRes.json() : undefined,
      environment: envRes.ok ? await envRes.json() : undefined,
    };
  } catch {
    return null;
  }
}
