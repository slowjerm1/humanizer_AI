import React, { useEffect, useMemo, useState } from 'react';

type ToolAction =
  | 'Proofread and polish'
  | 'Expand with supporting explanation'
  | 'Shorten and remove wordiness'
  | 'Create an abstract from this text'
  | 'Create a structured outline'
  | 'Generate research questions'
  | 'Review methodology critically'
  | 'Improve critical analysis'
  | 'Improve academic coherence'
  | 'Create a conclusion from supplied findings'\n  | 'Combine related sentences'\n  | 'Generate a problem statement'\n  | 'Generate research aims and objectives'\n  | 'Develop a literature review synthesis'\n  | 'Evaluate research limitations'\n  | 'Develop a paragraph from research notes';

type DocumentItem = { id: string; filename?: string; name?: string; created_at?: string; text?: string; [key: string]: unknown };\ntype HistoryItem = { id: string; mode?: string; created_at?: string; original_excerpt?: string; output_excerpt?: string };

const ACTIONS: ToolAction[] = [
  'Proofread and polish',
  'Expand with supporting explanation',
  'Shorten and remove wordiness',
  'Create an abstract from this text',
  'Create a structured outline',
  'Generate research questions',
  'Review methodology critically',
  'Improve critical analysis',
  'Improve academic coherence',
  'Create a conclusion from supplied findings',
];

const INSTRUCTIONS: Record<ToolAction, string> = {
  'Proofread and polish': 'Proofread for grammar, spelling, punctuation, clarity and academic fluency. Return the corrected text and preserve meaning, citations and terminology.',
  'Expand with supporting explanation': 'Expand the supplied material with logically connected explanation. Do not invent facts, data, citations or claims. Mark any information the author must supply.',
  'Shorten and remove wordiness': 'Make the supplied text concise. Remove repetition and unnecessary wording while preserving all substantive claims, evidence, citations and qualifications.',
  'Create an abstract from this text': 'Draft a structured academic abstract using only the supplied content. Include background, aim, method, key findings and conclusion only where supported. Use placeholders for missing information.',
  'Create a structured outline': 'Create a logically ordered academic outline with headings and subheadings based only on the supplied topic and material. Identify missing sections rather than inventing content.',
  'Generate research questions': 'Generate focused, answerable research questions and aligned objectives from the supplied topic. Explain the alignment and avoid assuming findings.',
  'Review methodology critically': 'Critically review the described methodology for design alignment, sampling, data collection, analysis, validity, reliability, ethics and limitations. Distinguish explicit information from missing details.',
  'Improve critical analysis': 'Strengthen critical reasoning by distinguishing claims, evidence, assumptions, counterarguments and implications. Do not invent sources or findings.',
  'Improve academic coherence': 'Improve paragraph order, transitions, argument flow and terminology consistency without changing the argument or adding unsupported evidence.',
  'Create a conclusion from supplied findings': 'Draft a conclusion based strictly on the supplied findings and objectives. Do not introduce new evidence, citations or recommendations unsupported by the text.',\n  'Combine related sentences': 'Combine related sentences into clear, grammatically correct sentences. Preserve all meaning, qualifications and citations; avoid run-on sentences.',\n  'Generate a problem statement': 'Develop a focused research problem statement from the supplied context. Separate established context, the specific problem, evidence provided, consequences and the knowledge gap. Mark missing evidence instead of inventing it.',\n  'Generate research aims and objectives': 'Draft one clear research aim and a concise set of specific, measurable, logically sequenced objectives aligned with the supplied topic and research questions.',\n  'Develop a literature review synthesis': 'Synthesize the supplied studies by themes, comparing findings, methods, contexts and limitations. Identify convergence and disagreement only when supported by the supplied material. Do not invent authors, sources, findings or gaps.',\n  'Evaluate research limitations': 'Identify explicit and potential limitations in the supplied study design, data, sampling, measurement, analysis and generalisability. Distinguish confirmed limitations from issues that require author clarification.',\n  'Develop a paragraph from research notes': 'Turn the supplied notes into a coherent academic paragraph with a clear topic sentence, evidence-led development and a concluding link. Do not add unsupported claims or citations.',
};

function makeReference(style: string, type: string, fields: Record<string, string>) {
  const author = fields.author.trim();
  const year = fields.year.trim() || 'n.d.';
  const title = fields.title.trim();
  const publication = fields.publication.trim();
  const doi = fields.doi.trim();
  const url = fields.url.trim();
  const access = fields.access.trim();
  if (!author || !title) return 'Enter at least an author or organisation and a title.';
  const authorYear = `${author} (${year})`;
  let harvard = '';
  if (type === 'Book') harvard = `${authorYear}. ${title}. ${fields.edition || '1st ed.'} ${publication}.`;
  else if (type === 'Journal article') harvard = `${authorYear}. ‘${title}’, ${publication}.${doi ? ` https://doi.org/${doi.replace(/^https?:\/\/(doi\.org\/)?/i, '')}` : ''}`;
  else if (type === 'Website') harvard = `${authorYear}. ${title}. ${publication ? `${publication}. ` : ''}${url ? `Available at: ${url}` : ''}${access ? ` (Accessed: ${access})` : ''}.`;
  else harvard = `${authorYear}. ${title}. ${publication}.${url ? ` Available at: ${url}` : ''}`;
  if (style === 'Harvard') return harvard;
  if (style === 'APA 7') return `${author}. (${year}). ${title}. ${publication}.${doi ? ` https://doi.org/${doi.replace(/^https?:\/\/(doi\.org\/)?/i, '')}` : url ? ` ${url}` : ''}`;
  if (style === 'MLA 9') return `${author}. “${title}.” ${publication}, ${year}.${url ? ` ${url}` : ''}`;
  if (style === 'Chicago') return `${author}. “${title}.” ${publication} (${year}).${url ? ` ${url}` : ''}`;
  if (style === 'IEEE') return `[${year}] ${author}, “${title},” ${publication}.${doi ? ` doi: ${doi}` : ''}`;
  return `${authorYear}. ${title}. ${publication}.`;
}

export default function AcademicWorkspace() {
  const [source, setSource] = useState('');
  const [action, setAction] = useState<ToolAction>('Proofread and polish');
  const [custom, setCustom] = useState('');
  const [output, setOutput] = useState('');
  const [warnings, setWarnings] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [model, setModel] = useState('local-engine');
  const [ollama, setOllama] = useState(false);
  const [docs, setDocs] = useState<DocumentItem[]>([]);\n  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [docBusy, setDocBusy] = useState(false);
  const [docMessage, setDocMessage] = useState('');
  const [style, setStyle] = useState('Harvard');
  const [type, setType] = useState('Journal article');
  const [fields, setFields] = useState({ author: '', year: '', title: '', publication: '', edition: '', doi: '', url: '', access: '' });
  const [reference, setReference] = useState('');
  const [draftToCheck, setDraftToCheck] = useState('');
  const [referenceList, setReferenceList] = useState('');
  const [citationAudit, setCitationAudit] = useState<string[]>([]);

  useEffect(() => {
    fetch('/api/ollama/status').then(r => r.json()).then(d => { setOllama(!!d.connected); setModel(d.activeModel || 'local-engine'); }).catch(() => {});
    void loadDocuments();\n    void loadHistory();
  }, []);

  async function loadHistory() {\n    try {\n      const response = await fetch('/api/v1/history?kind=writing&limit=8');\n      const data = await response.json();\n      if (response.ok) setHistory(data.writing || []);\n    } catch { /* optional while the API starts */ }\n  }\n\n  async function loadDocuments() {
    setDocBusy(true);
    try {
      const response = await fetch('/api/v1/documents');
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not load documents');
      setDocs(data.documents || []);
    } catch (error) {
      setDocMessage(error instanceof Error ? error.message : 'Document service unavailable');
    } finally { setDocBusy(false); }
  }

  async function runAction() {
    if (!source.trim()) return;
    setBusy(true); setWarnings([]); setOutput('');
    try {
      const response = await fetch('/api/v1/write', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: source,
          mode: 'academic',
          custom_instructions: [INSTRUCTIONS[action], custom.trim()].filter(Boolean).join('\n\nAdditional user instructions: '),
          rewrite_level: 'balanced',
          language: 'british_english',
          preserve_meaning: true,
          preserve_citations: true,
          preserve_structure: true,
          preserve_technical_terms: true,
          use_local_llm: ollama,
          llm_model: ollama ? model : undefined,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'The writing task failed');
      setOutput(String(data.text || ''));
      setWarnings(Array.isArray(data.warnings) ? data.warnings : []);
    } catch (error) {
      setWarnings([error instanceof Error ? error.message : 'Writing service unavailable']);
    } finally { setBusy(false); }
  }

  async function uploadDocument(file?: File) {
    if (!file) return;
    setDocBusy(true); setDocMessage('');
    try {
      const form = new FormData(); form.append('file', file);
      const response = await fetch('/api/v1/documents/upload', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Document upload failed');
      setDocMessage(`Imported ${file.name}. Extracted text is available in the document library.`);
      await loadDocuments();
    } catch (error) {
      setDocMessage(error instanceof Error ? error.message : 'Document upload failed');
    } finally { setDocBusy(false); }
  }

  async function openDocument(id: string) {
    try {
      const response = await fetch(`/api/v1/documents/${encodeURIComponent(id)}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not open document');
      setSource(String(data.text || data.extracted_text || ''));
      setDocMessage('Document text loaded into the academic editor.');
    } catch (error) { setDocMessage(error instanceof Error ? error.message : 'Could not open document'); }
  }

  const audit = useMemo(() => {
    if (!draftToCheck.trim() || !referenceList.trim()) return [];
    const refs = referenceList.split(/\r?\n/).map(x => x.trim()).filter(Boolean);
    return refs.map(ref => {
      const match = ref.match(/^(.+?)\s*\((\d{4}|n\.d\.)\)/i);
      const author = match?.[1]?.replace(/[.,]$/, '').trim();
      const year = match?.[2];
      const found = !!author && draftToCheck.toLowerCase().includes(author.toLowerCase()) && !!year && draftToCheck.includes(year);
      return `${found ? 'Matched' : 'Not located'} in draft: ${ref}`;
    });
  }, [draftToCheck, referenceList]);

  function copy(value: string) {
    if (value) void navigator.clipboard?.writeText(value);
  }

  return (
    <div className="max-w-6xl mx-auto space-y-5">
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div><h2 className="text-xl font-bold text-slate-900">Academic Studio & Writing Toolkit</h2><p className="text-sm text-slate-600 mt-1">Proofreading, academic development, critical analysis and research-document workflows.</p></div>
          <span className="rounded-full bg-slate-100 px-3 py-1 text-xs text-slate-700">{ollama ? `Ollama · ${model}` : 'Deterministic writing engine'}</span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <label className="text-xs font-semibold text-slate-700">Writing task<select value={action} onChange={e => setAction(e.target.value as ToolAction)} className="mt-1 w-full rounded-lg border border-slate-300 p-2.5 text-sm">{ACTIONS.map(x => <option key={x}>{x}</option>)}</select></label>
          <label className="text-xs font-semibold text-slate-700 md:col-span-2">Additional instructions<input value={custom} onChange={e => setCustom(e.target.value)} placeholder="e.g. retain first-person voice; use UK academic English" className="mt-1 w-full rounded-lg border border-slate-300 p-2.5 text-sm" /></label>
        </div>
        <textarea value={source} onChange={e => setSource(e.target.value)} placeholder="Paste your paragraph, research notes, draft, methodology or findings..." className="min-h-[190px] w-full rounded-xl border border-slate-300 p-3 text-sm leading-6" />
        <div className="flex flex-wrap gap-2 items-center"><button onClick={() => void runAction()} disabled={!source.trim() || busy} className="rounded-full bg-[#0F3C65] px-5 py-2.5 text-sm font-semibold text-white disabled:opacity-50">{busy ? 'Working…' : 'Run writing task'}</button><button onClick={() => { setSource(''); setOutput(''); setWarnings([]); }} className="rounded-full border border-slate-300 px-4 py-2 text-sm">Clear</button><span className="text-xs text-slate-500">Outputs must be checked against the original research and sources.</span></div>
        {warnings.map((w, i) => <p key={i} className="rounded-lg bg-amber-50 p-2 text-xs text-amber-900">{w}</p>)}
        {output && <div className="space-y-2"><div className="flex items-center justify-between"><h3 className="font-semibold text-sm">Generated result</h3><button onClick={() => copy(output)} className="text-xs font-semibold text-[#0F3C65]">Copy result</button></div><textarea readOnly value={output} className="min-h-[190px] w-full rounded-xl border border-slate-300 bg-slate-50 p-3 text-sm leading-6" /></div>}
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
        <h3 className="font-bold text-lg">Research document library</h3>
        <p className="text-sm text-slate-600">Import supported documents, open extracted text in the editor, and export saved documents from the document service.</p>
        <div className="flex flex-wrap items-center gap-3"><input type="file" accept=".txt,.md,.docx,.pdf" onChange={e => void uploadDocument(e.target.files?.[0])} className="max-w-full text-sm" /><button onClick={() => void loadDocuments()} className="rounded-full border px-3 py-2 text-xs">Refresh library</button><span className="text-xs text-slate-500">{docBusy ? 'Processing…' : docMessage}</span></div>
        {docs.length ? <div className="divide-y rounded-xl border">{docs.map((doc, i) => <div key={doc.id || i} className="flex flex-wrap items-center justify-between gap-2 p-3"><div className="min-w-0"><p className="truncate text-sm font-medium">{String(doc.filename || doc.name || doc.id || 'Document')}</p><p className="text-xs text-slate-500">{String(doc.created_at || '')}</p></div><div className="flex flex-wrap gap-2"><button onClick={() => doc.id && void openDocument(doc.id)} className="text-xs font-semibold text-[#0F3C65]">Open in editor</button>{(['txt','docx','pdf'] as const).map(format => <a key={format} href={\`/api/v1/documents/\${encodeURIComponent(doc.id)}/export?format=\${format}\`} className="text-xs text-slate-600 underline">{format.toUpperCase()}</a>)}<button onClick={async () => { if (!doc.id) return; const response = await fetch(\`/api/v1/documents/\${encodeURIComponent(doc.id)}\`, { method: 'DELETE' }); if (response.ok) await loadDocuments(); }} className="text-xs text-red-700">Delete</button></div></div>)}</div> : <p className="text-xs text-slate-500">No saved documents returned by the API yet.</p>}
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
        <div className="flex items-center justify-between gap-2"><h3 className="font-bold text-lg">Recent writing history</h3><button onClick={() => void loadHistory()} className="text-xs underline">Refresh</button></div>{history.length ? <div className="divide-y rounded-xl border">{history.map(item => <div key={item.id} className="p-3"><div className="flex justify-between gap-2 text-xs"><b>{item.mode || "Writing session"}</b><span className="text-slate-500">{item.created_at || ""}</span></div><p className="mt-1 text-xs text-slate-600">{item.output_excerpt || item.original_excerpt || "Saved session"}</p><button onClick={async () => { const response = await fetch(`/api/v1/history/writing/${encodeURIComponent(item.id)}`); const data = await response.json(); if (response.ok) { setSource(String(data.original_text || "")); setOutput(String(data.output_text || "")); } }} className="mt-1 text-xs font-semibold text-[#0F3C65]">Restore session</button></div>)}</div> : <p className="text-xs text-slate-500">No saved writing sessions yet.</p>}<h3 className="font-bold text-lg">Multi-style reference generator</h3>
        <p className="text-xs text-slate-600">Creates a formatted draft reference from supplied metadata. It does not discover or verify publication records.</p>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="text-xs font-semibold">Citation style<select value={style} onChange={e => setStyle(e.target.value)} className="mt-1 w-full rounded-lg border p-2 text-sm">{['Harvard','APA 7','MLA 9','Chicago','IEEE','Vancouver'].map(x => <option>{x}</option>)}</select></label>
          <label className="text-xs font-semibold">Source type<select value={type} onChange={e => setType(e.target.value)} className="mt-1 w-full rounded-lg border p-2 text-sm">{['Journal article','Book','Website','Report'].map(x => <option>{x}</option>)}</select></label>
          {([['author','Author / organisation'],['year','Year'],['title','Title'],['publication','Journal / publisher / site'],['edition','Edition (books)'],['doi','DOI'],['url','URL'],['access','Access date']] as const).map(([key,label]) => <label key={key} className="text-xs font-semibold">{label}<input value={fields[key]} onChange={e => setFields(old => ({...old,[key]:e.target.value}))} className="mt-1 w-full rounded-lg border p-2 text-sm" /></label>)}
        </div>
        <button onClick={() => setReference(makeReference(style,type,fields))} className="rounded-full bg-[#0F3C65] px-4 py-2 text-sm font-semibold text-white">Generate reference</button>
        {reference && <div className="rounded-lg bg-slate-50 p-3 text-sm"><p>{reference}</p><button onClick={() => copy(reference)} className="mt-2 text-xs font-semibold text-[#0F3C65]">Copy reference</button></div>}
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
        <h3 className="font-bold text-lg">Citation consistency audit</h3>
        <p className="text-xs text-slate-600">Checks whether author–year strings from your pasted reference list appear in the draft. This is a text-presence check, not source verification.</p>
        <label className="block text-xs font-semibold">Draft text<textarea value={draftToCheck} onChange={e => setDraftToCheck(e.target.value)} className="mt-1 min-h-28 w-full rounded-lg border p-2 text-sm" /></label>
        <label className="block text-xs font-semibold">Reference list (one reference per line)<textarea value={referenceList} onChange={e => setReferenceList(e.target.value)} className="mt-1 min-h-28 w-full rounded-lg border p-2 text-sm" /></label>
        <button onClick={() => setCitationAudit(audit)} className="rounded-full border px-4 py-2 text-sm">Check citation presence</button>
        {citationAudit.length > 0 && <ul className="space-y-1 text-xs">{citationAudit.map((x,i) => <li key={i} className="rounded bg-slate-50 p-2">{x}</li>)}</ul>}
      </section>
    </div>
  );
}
