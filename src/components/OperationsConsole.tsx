import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  BarChart2,
  Database,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react';

/**
 * Operations console: a single surface for the production machinery that backs
 * the writing tools — run traces, the offline evaluation suite, the versioned
 * model/prompt registry with drift, and the background job queue with live
 * server-sent streaming. Everything here reads the same local FastAPI
 * service the rest of the app uses; nothing calls a third party.
 */

type Tab = 'traces' | 'evals' | 'registry' | 'jobs';

const TABS: { id: Tab; label: string; icon: React.ReactNode }[] = [
  { id: 'traces', label: 'Run Traces', icon: <Activity className="w-4 h-4" /> },
  { id: 'evals', label: 'Evaluations', icon: <BarChart2 className="w-4 h-4" /> },
  { id: 'registry', label: 'Registry', icon: <Database className="w-4 h-4" /> },
  { id: 'jobs', label: 'Job Queue', icon: <Layers className="w-4 h-4" /> },
];

const JOB_MODES = [
  'human_written',
  'academic',
  'paraphrase',
  'formal',
  'simple',
  'expand',
  'shorten',
  'journal',
];

const SAMPLE_JOB_TEXT =
  'Modern technology has made it very easy for people to find information and learn new things. However, it is important to use these digital tools carefully in order to maintain focus and achieve better results in our daily work.';

async function readBody(response: Response): Promise<any> {
  const text = await response.text();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text };
  }
}

async function apiGet<T = any>(url: string): Promise<T> {
  const response = await fetch(url);
  const data = await readBody(response);
  if (!response.ok) throw new Error(data?.detail || `Request failed (${response.status})`);
  return data as T;
}

async function apiPost<T = any>(url: string, body?: unknown): Promise<T> {
  const response = await fetch(url, {
    method: 'POST',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await readBody(response);
  if (!response.ok) throw new Error(data?.detail || `Request failed (${response.status})`);
  return data as T;
}

function Card({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={`bg-white border border-[#E0E4E8] rounded-2xl shadow-sm ${className}`}>{children}</div>
  );
}

function Stat({ label, value, hint }: { label: string; value: React.ReactNode; hint?: string }) {
  return (
    <div className="bg-[#F8F9FA] border border-[#E5E7EB] rounded-xl px-3 py-2">
      <div className="text-[10px] font-semibold uppercase tracking-wide text-[#6B7280]">{label}</div>
      <div className="text-lg font-bold text-[#0F3C65] leading-tight">{value}</div>
      {hint && <div className="text-[10px] text-[#6B7280] mt-0.5">{hint}</div>}
    </div>
  );
}

function Pill({ tone = 'slate', children }: { tone?: 'slate' | 'green' | 'amber' | 'red' | 'blue'; children: React.ReactNode }) {
  const tones: Record<string, string> = {
    slate: 'bg-[#F3F4F6] text-[#4B5563] border-[#E5E7EB]',
    green: 'bg-[#ECFDF5] text-[#047857] border-[#A7F3D0]',
    amber: 'bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]',
    red: 'bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]',
    blue: 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]',
  };
  return (
    <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-semibold ${tones[tone]}`}>
      {children}
    </span>
  );
}

function PrettyJson({ value }: { value: unknown }) {
  return (
    <pre className="mt-1 max-h-72 overflow-auto rounded-lg bg-[#0F172A] text-[#E2E8F0] text-[10px] leading-relaxed p-3">
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

function SectionHead({ title, subtitle, action }: { title: string; subtitle?: string; action?: React.ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-3 mb-4">
      <div>
        <h2 className="text-lg font-bold text-[#111827]">{title}</h2>
        {subtitle && <p className="text-xs text-[#6B7280] mt-0.5 max-w-2xl">{subtitle}</p>}
      </div>
      {action}
    </div>
  );
}

function ErrorNote({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] text-[#B91C1C] text-xs px-3 py-2">
      {message}
    </div>
  );
}

function Loading({ label }: { label: string }) {
  return (
    <div className="flex items-center gap-2 text-xs text-[#6B7280] py-6 justify-center">
      <Loader2 className="w-4 h-4 animate-spin" />
      {label}
    </div>
  );
}

const fmtMs = (value: number | null | undefined) =>
  value === null || value === undefined ? '—' : `${Math.round(value)} ms`;

const fmtTime = (value?: string | null) => {
  if (!value) return '—';
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString();
};

/* ------------------------------------------------------------------ traces */

function TracesPanel() {
  const [summary, setSummary] = useState<any>(null);
  const [traces, setTraces] = useState<any[]>([]);
  const [detail, setDetail] = useState<any>(null);
  const [kindFilter, setKindFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const query = kindFilter ? `?kind=${encodeURIComponent(kindFilter)}&limit=100` : '?limit=100';
      const [summaryData, listData] = await Promise.all([
        apiGet('/api/v1/traces/summary?window_days=7'),
        apiGet(`/api/v1/traces${query}`),
      ]);
      setSummary(summaryData);
      setTraces(listData.traces || []);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Traces could not be loaded.');
    } finally {
      setLoading(false);
    }
  }, [kindFilter]);

  useEffect(() => {
    void load();
  }, [load]);

  const prune = async () => {
    try {
      await apiPost('/api/v1/traces/prune?keep_days=30');
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prune failed.');
    }
  };

  return (
    <Card className="p-5">
      <SectionHead
        title="Run traces"
        subtitle="One record per writing/detection run: which engine served it, whether it fell back, cache behaviour and latency. Traces store a hash of the input, never the raw text."
        action={
          <div className="flex items-center gap-2">
            <select
              value={kindFilter}
              onChange={(event) => setKindFilter(event.target.value)}
              className="text-xs border border-[#E5E7EB] rounded-full px-3 py-1.5 bg-white text-[#4B5563]"
            >
              <option value="">All kinds</option>
              <option value="writing">Writing</option>
              <option value="detection">Detection</option>
              <option value="eval">Eval</option>
            </select>
            <button onClick={() => void load()} className="flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-full bg-[#0F3C65] text-white hover:bg-[#0B2E4E] cursor-pointer">
              <RefreshCw className="w-3.5 h-3.5" /> Refresh
            </button>
            <button onClick={() => void prune()} className="flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-full border border-[#E5E7EB] text-[#4B5563] hover:bg-[#F3F4F6] cursor-pointer">
              <Trash2 className="w-3.5 h-3.5" /> Prune &gt;30d
            </button>
          </div>
        }
      />

      {summary && summary.enabled === false && (
        <div className="mb-3 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] text-[#B45309] text-xs px-3 py-2">
          Tracing is disabled on this server (HUMANISEAI_TRACES_ENABLED=0).
        </div>
      )}
      {error && <div className="mb-3"><ErrorNote message={error} /></div>}

      {summary && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 mb-4">
          <Stat label="Runs (7d)" value={summary.total ?? 0} />
          <Stat label="Cache hit rate" value={summary.cache_hit_rate === null || summary.cache_hit_rate === undefined ? '—' : `${Math.round(summary.cache_hit_rate * 100)}%`} />
          <Stat label="Latency p50" value={fmtMs(summary.latency_ms?.p50)} />
          <Stat label="Latency p95" value={fmtMs(summary.latency_ms?.p95)} />
          <Stat label="Cloud runs" value={summary.cloud_runs ?? 0} hint="third-party calls" />
          <Stat label="Local LLM runs" value={summary.local_runs ?? 0} hint="Ollama/CrewAI" />
        </div>
      )}

      {loading ? (
        <Loading label="Loading traces…" />
      ) : traces.length === 0 ? (
        <p className="text-xs text-[#6B7280] py-6 text-center">No traces recorded yet. Run a rewrite or an analysis to populate this view.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-[10px] uppercase tracking-wide text-[#6B7280] border-b border-[#E5E7EB]">
                <th className="py-2 pr-3">Time</th>
                <th className="py-2 pr-3">Kind</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Mode</th>
                <th className="py-2 pr-3">Engine</th>
                <th className="py-2 pr-3">Duration</th>
                <th className="py-2 pr-3">Cached</th>
                <th className="py-2" />
              </tr>
            </thead>
            <tbody>
              {traces.map((trace) => (
                <tr key={trace.id} className="border-b border-[#F1F3F5] hover:bg-[#F8F9FA]">
                  <td className="py-2 pr-3 whitespace-nowrap text-[#4B5563]">{fmtTime(trace.created_at)}</td>
                  <td className="py-2 pr-3"><Pill tone="blue">{trace.kind}</Pill></td>
                  <td className="py-2 pr-3">
                    <Pill tone={trace.status === 'ok' ? 'green' : trace.status === 'error' ? 'red' : 'amber'}>{trace.status}</Pill>
                  </td>
                  <td className="py-2 pr-3 text-[#4B5563]">{trace.mode || '—'}</td>
                  <td className="py-2 pr-3 text-[#4B5563] max-w-[220px] truncate" title={trace.engine || ''}>{trace.engine || '—'}</td>
                  <td className="py-2 pr-3 text-[#4B5563] whitespace-nowrap">{fmtMs(trace.duration_ms)}</td>
                  <td className="py-2 pr-3 text-[#4B5563]">{trace.cached ? 'yes' : 'no'}</td>
                  <td className="py-2">
                    <button
                      onClick={async () => {
                        try {
                          setDetail(await apiGet(`/api/v1/traces/${trace.id}`));
                        } catch (err) {
                          setError(err instanceof Error ? err.message : 'Trace could not be loaded.');
                        }
                      }}
                      className="text-[10px] font-semibold text-[#0F3C65] hover:underline cursor-pointer"
                    >
                      Details
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {detail && (
        <div className="mt-4 border-t border-[#E5E7EB] pt-4">
          <div className="flex items-center justify-between">
            <div className="text-sm font-bold text-[#111827]">Trace {detail.id}</div>
            <button onClick={() => setDetail(null)} className="p-1 text-[#6B7280] hover:text-[#111827] cursor-pointer" title="Close">
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 my-3">
            <Stat label="Text chars" value={detail.text_chars ?? '—'} />
            <Stat label="Prompt version" value={detail.prompt_version || '—'} />
            <Stat label="Local LLM" value={detail.used_local_llm ? 'yes' : 'no'} />
            <Stat label="Cloud LLM" value={detail.used_cloud_llm ? 'yes' : 'no'} />
          </div>
          {detail.error && <div className="mb-3"><ErrorNote message={detail.error} /></div>}
          {Array.isArray(detail.steps) && detail.steps.length > 0 && (
            <>
              <div className="text-[10px] font-bold uppercase tracking-wide text-[#6B7280] mb-1">Steps</div>
              <PrettyJson value={detail.steps} />
            </>
          )}
          {Array.isArray(detail.warnings) && detail.warnings.length > 0 && (
            <>
              <div className="text-[10px] font-bold uppercase tracking-wide text-[#6B7280] mt-3 mb-1">Warnings</div>
              <ul className="list-disc pl-5 text-[11px] text-[#4B5563] space-y-0.5">
                {detail.warnings.map((warning: string, index: number) => <li key={index}>{warning}</li>)}
              </ul>
            </>
          )}
          {detail.extra && Object.keys(detail.extra).length > 0 && (
            <>
              <div className="text-[10px] font-bold uppercase tracking-wide text-[#6B7280] mt-3 mb-1">Extra</div>
              <PrettyJson value={detail.extra} />
            </>
          )}
        </div>
      )}
    </Card>
  );
}

/* ------------------------------------------------------------------- evals */

function EvalsPanel() {
  const [samples, setSamples] = useState<any>(null);
  const [report, setReport] = useState<any>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    apiGet('/api/v1/evals/samples').then(setSamples).catch(() => undefined);
  }, []);

  const run = async () => {
    setRunning(true);
    setError('');
    try {
      setReport(await apiGet('/api/v1/evals/suite'));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The evaluation suite failed to run.');
    } finally {
      setRunning(false);
    }
  };

  const gradeTone = report?.grade === 'pass' ? 'green' : 'amber';

  return (
    <Card className="p-5">
      <SectionHead
        title="Offline evaluation suite"
        subtitle="Runs the curated labelled suite through the writing engine and reports measured numbers: determinism, meaning preservation, quality, latency and the descriptive detector shift. It is deterministic and writes no sessions."
        action={
          <button
            onClick={() => void run()}
            disabled={running}
            className="flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-full bg-[#0F3C65] text-white hover:bg-[#0B2E4E] disabled:opacity-50 cursor-pointer"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {running ? 'Running…' : 'Run suite'}
          </button>
        }
      />

      {samples && (
        <p className="text-xs text-[#6B7280] mb-4">
          Suite: {samples.count} labelled samples ·{' '}
          {['ai', 'human'].map((label) => {
            const count = (samples.samples || []).filter((sample: any) => sample.label === label).length;
            return `${count} ${label}`;
          }).join(' · ')}
        </p>
      )}

      {error && <div className="mb-3"><ErrorNote message={error} /></div>}

      {!report && !running && (
        <p className="text-xs text-[#6B7280] py-6 text-center">Run the suite to capture a reproducible quality baseline.</p>
      )}

      {report && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Pill tone={gradeTone}>grade: {report.grade}</Pill>
            <span className="text-xs text-[#6B7280]">Modes: {(report.suite?.modes || []).join(', ')}</span>
            <span className="text-xs text-[#6B7280]">· generated {fmtTime(report.generated_at)}</span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <Stat label="Latency p50" value={fmtMs(report.latency_ms?.p50)} />
            <Stat label="Latency p95" value={fmtMs(report.latency_ms?.p95)} />
            <Stat label="Max" value={fmtMs(report.latency_ms?.max)} />
            <Stat label="Total" value={fmtMs(report.latency_ms?.total)} hint={`warmup ${fmtMs(report.latency_ms?.warmup)}`} />
          </div>

          <div>
            <div className="text-[10px] font-bold uppercase tracking-wide text-[#6B7280] mb-1.5">Gates</div>
            <div className="space-y-1">
              {(report.gates || []).map((gate: any) => (
                <div key={gate.name} className="flex items-start gap-2 text-xs">
                  <Pill tone={gate.ok ? 'green' : 'red'}>{gate.ok ? 'pass' : 'review'}</Pill>
                  <span className="font-semibold text-[#111827]">{gate.name}</span>
                  <span className="text-[#6B7280]">{gate.detail}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <div className="text-[10px] font-bold uppercase tracking-wide text-[#6B7280] mb-1.5">Per mode</div>
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-[10px] uppercase tracking-wide text-[#6B7280] border-b border-[#E5E7EB]">
                  <th className="py-2 pr-3">Mode</th>
                  <th className="py-2 pr-3">Runs</th>
                  <th className="py-2 pr-3">Quality pass</th>
                  <th className="py-2 pr-3">Preservation errs</th>
                  <th className="py-2 pr-3">Determinism</th>
                  <th className="py-2 pr-3">Avg change rate</th>
                  <th className="py-2">Readability Δ</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(report.modes || {}).map(([mode, stats]: [string, any]) => (
                  <tr key={mode} className="border-b border-[#F1F3F5]">
                    <td className="py-2 pr-3 font-semibold text-[#111827]">{mode}</td>
                    <td className="py-2 pr-3 text-[#4B5563]">{stats.runs}</td>
                    <td className="py-2 pr-3 text-[#4B5563]">{Math.round((stats.quality_pass_rate ?? 0) * 100)}%</td>
                    <td className="py-2 pr-3 text-[#4B5563]">{stats.preservation_errors}</td>
                    <td className="py-2 pr-3 text-[#4B5563]">{Math.round((stats.determinism_rate ?? 0) * 100)}%</td>
                    <td className="py-2 pr-3 text-[#4B5563]">{Math.round((stats.avg_change_rate ?? 0) * 100)}%</td>
                    <td className="py-2 text-[#4B5563]">{stats.readability_delta ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {report.detector_separation && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              <Stat label="Detector ROC AUC" value={report.detector_separation.roc_auc ?? '—'} />
              <Stat label="AI mean" value={report.detector_separation.ai_mean ?? '—'} />
              <Stat label="Human mean" value={report.detector_separation.human_mean ?? '—'} />
              <Stat label="Suite AI/Human" value={`${report.suite?.ai ?? 0}/${report.suite?.human ?? 0}`} />
            </div>
          )}

          {Array.isArray(report.notes) && (
            <ul className="list-disc pl-5 text-[11px] text-[#6B7280] space-y-0.5">
              {report.notes.map((note: string, index: number) => <li key={index}>{note}</li>)}
            </ul>
          )}
        </div>
      )}
    </Card>
  );
}

/* ---------------------------------------------------------------- registry */

function RegistryPanel() {
  const [models, setModels] = useState<any>(null);
  const [drift, setDrift] = useState<any>(null);
  const [prompts, setPrompts] = useState<any>(null);
  const [promptDetail, setPromptDetail] = useState<any>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState('');

  const load = useCallback(async () => {
    setError('');
    try {
      const [modelsData, driftData, promptsData] = await Promise.all([
        apiGet('/api/v1/registry/models'),
        apiGet('/api/v1/registry/drift'),
        apiGet('/api/v1/prompts'),
      ]);
      setModels(modelsData);
      setDrift(driftData);
      setPrompts(promptsData);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The registry could not be loaded.');
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const rollback = async (name: string) => {
    setBusy(name);
    setError('');
    try {
      await apiPost(`/api/v1/registry/models/${encodeURIComponent(name)}/rollback`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rollback failed.');
    } finally {
      setBusy('');
    }
  };

  const showPrompt = async (name: string, version?: number) => {
    try {
      const suffix = version ? `?version=${version}` : '';
      setPromptDetail(await apiGet(`/api/v1/prompts/${encodeURIComponent(name)}${suffix}`));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prompt could not be loaded.');
    }
  };

  const driftTone = drift?.available ? (drift.level === 'stable' ? 'green' : drift.level === 'watch' ? 'amber' : 'red') : 'slate';

  return (
    <div className="space-y-4">
      <Card className="p-5">
        <SectionHead
          title="Serving models"
          subtitle="Every artifact the service serves from disk, the version currently serving and the metrics it was accepted on. Rollback re-activates the previous version without a redeploy."
          action={
            <button onClick={() => void load()} className="flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-full bg-[#0F3C65] text-white hover:bg-[#0B2E4E] cursor-pointer">
              <RefreshCw className="w-3.5 h-3.5" /> Refresh
            </button>
          }
        />
        {error && <div className="mb-3"><ErrorNote message={error} /></div>}

        <div className="mb-4">
          <div className="flex items-center gap-2 mb-1">
            <span className="text-[10px] font-bold uppercase tracking-wide text-[#6B7280]">Detection drift</span>
            {drift?.available ? <Pill tone={driftTone}>{drift.level} · PSI {drift.psi}</Pill> : <Pill tone="slate">no signal</Pill>}
          </div>
          {drift?.available ? (
            <p className="text-[11px] text-[#6B7280]">
              recent mean {drift.recent_mean} vs baseline {drift.baseline_mean} · {drift.recent_samples} recent / {drift.baseline_samples} baseline samples
            </p>
          ) : (
            <p className="text-[11px] text-[#6B7280]">{drift?.reason || 'Not enough detection traces yet to measure drift.'}</p>
          )}
        </div>

        {!models ? (
          <Loading label="Loading registry…" />
        ) : (models.models || []).length === 0 ? (
          <p className="text-xs text-[#6B7280] py-4">No models registered yet. The first rewrite or training run seeds the registry.</p>
        ) : (
          <div className="space-y-3">
            {(models.models || []).map((model: any) => (
              <div key={model.name} className="border border-[#E5E7EB] rounded-xl p-3">
                <div className="flex items-center justify-between gap-2 mb-2">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-bold text-[#111827]">{model.name}</span>
                    <Pill tone="blue">active v{model.active_version ?? '—'}</Pill>
                  </div>
                  <button
                    onClick={() => void rollback(model.name)}
                    disabled={busy === model.name}
                    className="flex items-center gap-1.5 text-[10px] font-semibold px-2.5 py-1 rounded-full border border-[#E5E7EB] text-[#4B5563] hover:bg-[#F3F4F6] disabled:opacity-50 cursor-pointer"
                  >
                    <RotateCcw className="w-3 h-3" /> Rollback
                  </button>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-[11px]">
                    <thead>
                      <tr className="text-left text-[10px] uppercase tracking-wide text-[#6B7280] border-b border-[#E5E7EB]">
                        <th className="py-1.5 pr-3">Version</th>
                        <th className="py-1.5 pr-3">Kind</th>
                        <th className="py-1.5 pr-3">Stage</th>
                        <th className="py-1.5 pr-3">Created</th>
                        <th className="py-1.5">Metrics</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(model.versions || []).map((version: any) => (
                        <tr key={version.id ?? version.version} className="border-b border-[#F1F3F5]">
                          <td className="py-1.5 pr-3 font-semibold text-[#111827]">
                            v{version.version} {version.is_active && <Pill tone="green">serving</Pill>}
                          </td>
                          <td className="py-1.5 pr-3 text-[#4B5563]">{version.kind}</td>
                          <td className="py-1.5 pr-3 text-[#4B5563]">{version.stage}</td>
                          <td className="py-1.5 pr-3 text-[#4B5563] whitespace-nowrap">{fmtTime(version.created_at)}</td>
                          <td className="py-1.5 text-[#4B5563] max-w-[280px] truncate" title={JSON.stringify(version.metrics || {})}>
                            {Object.keys(version.metrics || {}).length ? JSON.stringify(version.metrics) : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>

      <Card className="p-5">
        <SectionHead title="Prompt registry" subtitle="Writing-mode instructions are versioned data, so a tone change can be inspected, activated or rolled back without editing the writers." />
        {!prompts ? (
          <Loading label="Loading prompts…" />
        ) : (prompts.prompts || []).length === 0 ? (
          <p className="text-xs text-[#6B7280] py-4">No prompts registered yet.</p>
        ) : (
          <div className="space-y-2">
            {(prompts.prompts || []).map((prompt: any) => (
              <div key={prompt.name} className="flex items-center justify-between gap-2 border border-[#E5E7EB] rounded-xl px-3 py-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="text-xs font-semibold text-[#111827] truncate">{prompt.name}</span>
                  <Pill tone="blue">v{prompt.active_version}</Pill>
                  <span className="text-[10px] text-[#6B7280]">{prompt.versions?.length} version(s)</span>
                </div>
                <button onClick={() => void showPrompt(prompt.name)} className="text-[10px] font-semibold text-[#0F3C65] hover:underline cursor-pointer whitespace-nowrap">
                  View content
                </button>
              </div>
            ))}
          </div>
        )}

        {promptDetail && (
          <div className="mt-3 border-t border-[#E5E7EB] pt-3">
            <div className="flex items-center justify-between mb-1">
              <span className="text-xs font-bold text-[#111827]">
                {promptDetail.name} · v{promptDetail.version} {promptDetail.active ? '(active)' : ''}
              </span>
              <button onClick={() => setPromptDetail(null)} className="p-1 text-[#6B7280] hover:text-[#111827] cursor-pointer" title="Close">
                <X className="w-4 h-4" />
              </button>
            </div>
            <pre className="max-h-72 overflow-auto rounded-lg bg-[#F8F9FA] border border-[#E5E7EB] text-[11px] leading-relaxed p-3 whitespace-pre-wrap text-[#222222]">
              {promptDetail.content}
            </pre>
          </div>
        )}
      </Card>
    </div>
  );
}

/* --------------------------------------------------------------- job queue */

function JobsPanel() {
  const [jobs, setJobs] = useState<any[]>([]);
  const [stats, setStats] = useState<any>(null);
  const [text, setText] = useState(SAMPLE_JOB_TEXT);
  const [mode, setMode] = useState('human_written');
  const [progress, setProgress] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const streamRef = useRef<EventSource | null>(null);

  const load = useCallback(async () => {
    try {
      const [listData, statsData] = await Promise.all([
        apiGet('/api/v1/jobs?limit=25'),
        apiGet('/api/v1/jobs/stats'),
      ]);
      setJobs(listData.jobs || []);
      setStats(statsData);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Jobs could not be loaded.');
    }
  }, []);

  useEffect(() => {
    void load();
    return () => {
      streamRef.current?.close();
    };
  }, [load]);

  const streamJob = useCallback((jobId: string) => {
    streamRef.current?.close();
    setResult(null);
    setProgress({ status: 'queued', completed: 0, total: 0, message: 'Connecting…' });
    const source = new EventSource(`/api/v1/jobs/${jobId}/events`);
    streamRef.current = source;
    source.onmessage = (event) => {
      let payload: any;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return;
      }
      setProgress(payload);
      if (['done', 'failed', 'cancelled', 'interrupted', 'error', 'missing', 'timeout'].includes(payload.status)) {
        source.close();
        streamRef.current = null;
        if (payload.result) setResult(payload.result);
        void load();
      }
    };
    source.onerror = () => {
      source.close();
      streamRef.current = null;
    };
  }, [load]);

  const submit = async () => {
    if (!text.trim()) return;
    setSubmitting(true);
    setError('');
    try {
      const job = await apiPost('/api/v1/jobs/write', {
        text,
        mode,
        preserve_meaning: true,
        preserve_citations: true,
        preserve_structure: true,
        preserve_technical_terms: true,
      });
      streamJob(job.id);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The job could not be submitted.');
    } finally {
      setSubmitting(false);
    }
  };

  const cancel = async (jobId: string) => {
    try {
      await apiPost(`/api/v1/jobs/${jobId}/cancel`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cancel failed.');
    }
  };

  const pct =
    progress && progress.total > 0 ? Math.min(100, Math.round((progress.completed / progress.total) * 100)) : null;

  return (
    <div className="space-y-4">
      <Card className="p-5">
        <SectionHead
          title="Background job queue"
          subtitle="Submit a rewrite as a background job and watch it progress over server-sent events. The request returns immediately; the result is collected once the job reaches a terminal state."
          action={
            <button onClick={() => void load()} className="flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-full bg-[#0F3C65] text-white hover:bg-[#0B2E4E] cursor-pointer">
              <RefreshCw className="w-3.5 h-3.5" /> Refresh
            </button>
          }
        />
        {error && <div className="mb-3"><ErrorNote message={error} /></div>}

        {stats && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mb-4">
            <Stat label="Total" value={stats.total ?? 0} />
            <Stat label="Queued" value={stats.by_status?.queued ?? 0} />
            <Stat label="Running" value={stats.by_status?.running ?? 0} />
            <Stat label="Completed" value={stats.by_status?.done ?? 0} />
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
          <div className="lg:col-span-2">
            <label className="text-xs font-semibold text-[#4B5563]">Text</label>
            <textarea
              value={text}
              onChange={(event) => setText(event.target.value)}
              className="mt-1 w-full h-32 rounded-xl border border-[#E5E7EB] bg-white p-3 text-xs text-[#222222] focus:outline-none focus:border-[#0F3C65]"
            />
          </div>
          <div>
            <label className="text-xs font-semibold text-[#4B5563]">Mode</label>
            <select
              value={mode}
              onChange={(event) => setMode(event.target.value)}
              className="mt-1 w-full text-xs border border-[#E5E7EB] rounded-xl px-3 py-2 bg-white text-[#4B5563]"
            >
              {JOB_MODES.map((value) => (
                <option key={value} value={value}>{value}</option>
              ))}
            </select>
            <button
              onClick={() => void submit()}
              disabled={submitting || !text.trim()}
              className="mt-2 w-full flex items-center justify-center gap-1.5 text-xs font-semibold px-3 py-2 rounded-full bg-[#0F3C65] text-white hover:bg-[#0B2E4E] disabled:opacity-50 cursor-pointer"
            >
              {submitting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              Submit job
            </button>
          </div>
        </div>

        {progress && (
          <div className="mt-4">
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="font-semibold text-[#111827]">
                Streaming: {progress.status} {progress.completed !== undefined && progress.total ? `(${progress.completed}/${progress.total})` : ''}
              </span>
              <span className="text-[#6B7280]">{progress.message || ''}</span>
            </div>
            <div className="h-2 w-full rounded-full bg-[#F3F4F6] overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${progress.status === 'failed' || progress.status === 'error' ? 'bg-[#B91C1C]' : 'bg-[#0F3C65]'}`}
                style={{ width: `${pct ?? (['done', 'failed', 'cancelled', 'interrupted', 'error'].includes(progress.status) ? 100 : 10)}%` }}
              />
            </div>
          </div>
        )}

        {result && result.text && (
          <div className="mt-4">
            <div className="text-[10px] font-bold uppercase tracking-wide text-[#6B7280] mb-1">Result</div>
            <pre className="max-h-72 overflow-auto rounded-lg bg-[#F8F9FA] border border-[#E5E7EB] text-[11px] leading-relaxed p-3 whitespace-pre-wrap text-[#222222]">
              {result.text}
            </pre>
          </div>
        )}
      </Card>

      <Card className="p-5">
        <SectionHead title="Recent jobs" />
        {jobs.length === 0 ? (
          <p className="text-xs text-[#6B7280] py-4 text-center">No jobs yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-[10px] uppercase tracking-wide text-[#6B7280] border-b border-[#E5E7EB]">
                  <th className="py-2 pr-3">Created</th>
                  <th className="py-2 pr-3">Kind</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Progress</th>
                  <th className="py-2 pr-3">Message</th>
                  <th className="py-2" />
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => (
                  <tr key={job.id} className="border-b border-[#F1F3F5]">
                    <td className="py-2 pr-3 text-[#4B5563] whitespace-nowrap">{fmtTime(job.created_at)}</td>
                    <td className="py-2 pr-3 text-[#4B5563]">{job.kind}</td>
                    <td className="py-2 pr-3">
                      <Pill tone={job.status === 'done' ? 'green' : job.status === 'failed' ? 'red' : job.status === 'running' ? 'blue' : 'slate'}>
                        {job.status}
                      </Pill>
                    </td>
                    <td className="py-2 pr-3 text-[#4B5563]">{job.completed}/{job.total}</td>
                    <td className="py-2 pr-3 text-[#6B7280] max-w-[240px] truncate" title={job.message || ''}>{job.message || '—'}</td>
                    <td className="py-2 whitespace-nowrap">
                      {['queued', 'running'].includes(job.status) && (
                        <>
                          <button onClick={() => streamJob(job.id)} className="text-[10px] font-semibold text-[#0F3C65] hover:underline mr-3 cursor-pointer">Stream</button>
                          <button onClick={() => void cancel(job.id)} className="text-[10px] font-semibold text-[#B91C1C] hover:underline cursor-pointer">Cancel</button>
                        </>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}

export default function OperationsConsole() {
  const [tab, setTab] = useState<Tab>('traces');

  return (
    <div className="max-w-6xl mx-auto space-y-4">
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
        {TABS.map((entry) => (
          <button
            key={entry.id}
            onClick={() => setTab(entry.id)}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold whitespace-nowrap transition cursor-pointer ${
              tab === entry.id
                ? 'bg-[#FFF2BA] text-[#0F3C65]'
                : 'text-[#6B7280] hover:text-[#111827] hover:bg-white border border-transparent hover:border-[#E5E7EB]'
            }`}
          >
            {entry.icon}
            {entry.label}
          </button>
        ))}
      </div>

      {tab === 'traces' && <TracesPanel />}
      {tab === 'evals' && <EvalsPanel />}
      {tab === 'registry' && <RegistryPanel />}
      {tab === 'jobs' && <JobsPanel />}
    </div>
  );
}
