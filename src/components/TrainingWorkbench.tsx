import { useEffect, useState, type ChangeEvent, type FormEvent } from 'react';

type DatasetStatus = {
  total: number;
  human: number;
  ai: number;
  paired: number;
  detector_ready: boolean;
  ollama_export_ready: boolean;
  ollama?: { available?: boolean; default_model?: string; models?: string[] };
  detector?: { type?: string; trained_metadata?: { metrics?: Record<string, number> } | null };
};

const API = '/api/v1';
type DatasetExample = { id: string; text: string; label: string; source: string; input?: string; output?: string };

export default function TrainingWorkbench() {
  const [status, setStatus] = useState<DatasetStatus | null>(null);
  const [examples, setExamples] = useState<DatasetExample[]>([]);
  const [text, setText] = useState('');
  const [label, setLabel] = useState<'human' | 'ai'>('human');
  const [pairInput, setPairInput] = useState('');
  const [pairOutput, setPairOutput] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);

  const refresh = async () => {
    try {
      const response = await fetch(`${API}/training/dataset`);
      if (!response.ok) throw new Error('FastAPI training service is unavailable.');
      setStatus(await response.json());
      const examplesResponse = await fetch(`${API}/training/dataset/examples?limit=6`);
      if (examplesResponse.ok) setExamples((await examplesResponse.json()).examples || []);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Unable to load training status.');
    }
  };

  useEffect(() => { void refresh(); }, []);

  const saveExample = async (event: FormEvent) => {
    event.preventDefault();
    if (!text.trim()) return;
    setBusy(true); setNotice('');
    try {
      const response = await fetch(`${API}/training/dataset/examples`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, label, input: pairInput, output: pairOutput }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not save example.');
      setText(''); setPairInput(''); setPairOutput('');
      setNotice('Example saved to the shared local training dataset.');
      await refresh();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Save failed.');
    } finally { setBusy(false); }
  };

  const importCsv = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setBusy(true); setNotice('');
    try {
      const form = new FormData(); form.append('file', file);
      const response = await fetch(`${API}/training/dataset/import`, { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'CSV import failed.');
      setNotice(`Imported ${data.added} examples; skipped ${data.skipped} rows.`);
      await refresh();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'CSV import failed.');
    } finally { setBusy(false); event.target.value = ''; }
  };

  const trainDetector = async () => {
    setBusy(true); setNotice('');
    try {
      const response = await fetch(`${API}/training/dataset/train-detector`, { method: 'POST' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Detector training failed.');
      const m = data.metadata?.metrics || {};
      setNotice(`Detector trained. Holdout accuracy: ${Math.round((m.accuracy || 0) * 100)}%; F1: ${(m.f1 || 0).toFixed(3)}. Review the holdout metrics before relying on it.`);
      await refresh();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Detector training failed.');
    } finally { setBusy(false); }
  };

  return (
    <section className="border border-[#DCE4EC] rounded-xl p-4 space-y-4">
      <div>
        <div className="text-sm font-bold text-[#0F3C65]">Python AI training workspace</div>
        <p className="text-xs text-slate-500 mt-1">One shared local dataset powers detector training and creates instruction/response exports for model fine-tuning.</p>
      </div>

      {status ? (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {[
            ['Examples', status.total], ['Human', status.human], ['AI', status.ai], ['Rewrite pairs', status.paired],
          ].map(([name, value]) => (
            <div key={name} className="rounded-lg bg-slate-50 border border-slate-200 p-2">
              <div className="text-[10px] text-slate-500">{name}</div>
              <div className="text-lg font-bold text-[#0F3C65]">{value}</div>
            </div>
          ))}
        </div>
      ) : <div className="text-xs text-slate-500">Connecting to FastAPI…</div>}

      <div className="rounded-lg border border-slate-200 overflow-hidden">
        <div className="px-3 py-2 bg-slate-50 text-xs font-semibold text-[#0F3C65]">Recent dataset examples</div>
        {examples.length ? examples.map(example => (
          <div key={example.id} className="px-3 py-2 border-t border-slate-100">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] text-slate-500">{example.source}</span>
              <span className={`text-[10px] font-semibold ${example.label === 'human' ? 'text-emerald-700' : 'text-violet-700'}`}>{example.label}</span>
            </div>
            <p className="text-xs text-slate-700 line-clamp-2">{example.text}</p>
          </div>
        )) : <p className="px-3 py-3 text-xs text-slate-500">No examples saved yet.</p>}
      </div>

      <div className="flex flex-wrap gap-2 text-xs">
        <span className={`rounded-full px-2.5 py-1 ${status?.ollama?.available ? 'bg-emerald-100 text-emerald-800' : 'bg-slate-100 text-slate-600'}`}>
          Ollama {status?.ollama?.available ? 'connected' : 'not detected'}
        </span>
        <span className="rounded-full px-2.5 py-1 bg-slate-100 text-slate-600">
          Detector: {status?.detector?.type || 'checking'}
        </span>
      </div>

      <form onSubmit={saveExample} className="space-y-2">
        <div className="text-xs font-semibold text-[#0F3C65]">Add a labelled detector example</div>
        <textarea value={text} onChange={e => setText(e.target.value)} required placeholder="Paste a complete human-written or AI-generated example…" className="w-full min-h-20 border border-slate-300 rounded-lg p-2.5 text-xs" />
        <div className="flex gap-2">
          <select value={label} onChange={e => setLabel(e.target.value as 'human' | 'ai')} className="border border-slate-300 rounded-lg px-2 py-2 text-xs bg-white">
            <option value="human">Human-written</option>
            <option value="ai">AI-generated</option>
          </select>
          <span className="text-[11px] text-slate-500 self-center">Use verified labels; avoid mixing authorship categories.</span>
        </div>
        <div className="text-xs font-semibold text-[#0F3C65] pt-2">Optional Ollama fine-tuning pair</div>
        <textarea value={pairInput} onChange={e => setPairInput(e.target.value)} placeholder="Input / instruction sent to the model…" className="w-full min-h-14 border border-slate-300 rounded-lg p-2.5 text-xs" />
        <textarea value={pairOutput} onChange={e => setPairOutput(e.target.value)} placeholder="Desired response / human-edited target…" className="w-full min-h-14 border border-slate-300 rounded-lg p-2.5 text-xs" />
        <button disabled={busy || !text.trim()} className="rounded-lg bg-[#0F3C65] text-white text-xs font-semibold px-4 py-2 disabled:opacity-50">{busy ? 'Working…' : 'Save example'}</button>
      </form>

      <div className="flex flex-wrap gap-2 border-t border-slate-200 pt-3">
        <label className="rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold cursor-pointer hover:bg-slate-50">
          Import labelled CSV
          <input type="file" accept=".csv,text/csv" className="hidden" onChange={importCsv} disabled={busy} />
        </label>
        <button onClick={trainDetector} disabled={busy || !status?.detector_ready} className="rounded-lg bg-emerald-700 text-white px-3 py-2 text-xs font-semibold disabled:opacity-40">
          Train AI detector
        </button>
        <a href={`${API}/training/dataset/export/ollama`} className={`rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold ${status?.ollama_export_ready ? 'hover:bg-slate-50' : 'opacity-40 pointer-events-none'}`}>
          Export Ollama JSONL
        </a>
        <button onClick={() => void refresh()} className="rounded-lg border border-slate-300 px-3 py-2 text-xs">Refresh</button>
      </div>
      <p className="text-[11px] text-slate-500">Detector training requires at least 20 examples: 10 human and 10 AI. Ollama export requires at least one input/target pair. Export prepares fine-tuning data; model-weight fine-tuning requires a compatible external training runtime and is not performed by Ollama itself.</p>
      {notice && <div role="status" className="rounded-lg bg-blue-50 border border-blue-100 text-blue-900 p-2.5 text-xs">{notice}</div>}
    </section>
  );
}
