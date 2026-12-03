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
  | 'Create a conclusion from supplied findings'
  | 'Combine related sentences'
  | 'Generate a problem statement'
  | 'Generate research aims and objectives'
  | 'Develop a literature review synthesis'
  | 'Evaluate research limitations'
  | 'Develop a paragraph from research notes';

type DocumentItem = { id: string; filename?: string; name?: string; created_at?: string; text?: string; [key: string]: unknown };
type HistoryItem = { id: string; mode?: string; created_at?: string; original_excerpt?: string; output_excerpt?: string };
type BatchResult = { filename: string; status: 'ok' | 'error'; error?: string; document_id?: string; word_count?: number; sections_processed?: number; text?: string };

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
  'Combine related sentences',
  'Generate a problem statement',
  'Generate research aims and objectives',
  'Develop a literature review synthesis',
  'Evaluate research limitations',
  'Develop a paragraph from research notes',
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
  'Create a conclusion from supplied findings': 'Draft a conclusion based strictly on the supplied findings and objectives. Do not introduce new evidence, citations or recommendations unsupported by the text.',
  'Combine related sentences': 'Combine related sentences into clear, grammatically correct sentences. Preserve all meaning, qualifications and citations; avoid run-on sentences.',
  'Generate a problem statement': 'Develop a focused research problem statement from the supplied context. Separate established context, the specific problem, evidence provided, consequences and the knowledge gap. Mark missing evidence instead of inventing it.',
  'Generate research aims and objectives': 'Draft one clear research aim and a concise set of specific, measurable, logically sequenced objectives aligned with the supplied topic and research questions.',
  'Develop a literature review synthesis': 'Synthesize the supplied studies by themes, comparing findings, methods, contexts and limitations. Identify convergence and disagreement only when supported by the supplied material. Do not invent authors, sources, findings or gaps.',
  'Evaluate research limitations': 'Identify explicit and potential limitations in the supplied study design, data, sampling, measurement, analysis and generalisability. Distinguish confirmed limitations from issues that require author clarification.',
  'Develop a paragraph from research notes': 'Turn the supplied notes into a coherent academic paragraph with a clear topic sentence, evidence-led development and a concluding link. Do not add unsupported claims or citations.',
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
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [docBusy, setDocBusy] = useState(false);
  const [docMessage, setDocMessage] = useState('');
  const [batchOperation, setBatchOperation] = useState<'extract' | 'rewrite'>('extract');
  const [batchResults, setBatchResults] = useState<BatchResult[]>([]);
  const [style, setStyle] = useState('Harvard');
  const [type, setType] = useState('Journal article');
  const [fields, setFields] = useState({ author: '', year: '', title: '', publication: '', edition: '', doi: '', url: '', access: '' });
  const [reference, setReference] = useState('');
  const [draftToCheck, setDraftToCheck] = useState('');
  const [referenceList, setReferenceList] = useState('');
  const [citationAudit, setCitationAudit] = useState<string[]>([]);
  const [comparisonText, setComparisonText] = useState('');
  const [analyticsText, setAnalyticsText] = useState('');
  const [draftSaved, setDraftSaved] = useState(false);

  useEffect(() => {
    fetch('/api/ollama/status').then(r => r.json()).then(d => { setOllama(!!d.connected); setModel(d.activeModel || 'local-engine'); }).catch(() => {});
    void loadDocuments();
    void loadHistory();
  }, []);

  async function loadHistory() {
    try {
      const response = await fetch('/api/v1/history?kind=writing&limit=8');
      const data = await response.json();
      if (response.ok) setHistory(data.writing || []);
    } catch { /* optional while the API starts */ }
  }

  async function loadDocuments() {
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

  async function uploadBatch(files: FileList | null) {
    if (!files?.length) return;
    setDocBusy(true); setDocMessage(''); setBatchResults([]);
    try {
      const form = new FormData();
      Array.from(files).forEach(file => form.append('files', file));
      form.append('operation', batchOperation);
      form.append('mode', 'academic');
      const response = await fetch('/api/v1/documents/batch', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Batch document processing failed');
      const results: BatchResult[] = Array.isArray(data.results) ? data.results : [];
      setBatchResults(results);
      const succeeded = results.filter(item => item.status === 'ok').length;
      const failed = results.length - succeeded;
      setDocMessage(`${succeeded} document(s) succeeded; ${failed} failed. Operation: ${batchOperation}.`);
      await loadDocuments();
    } catch (error) {
      setDocMessage(error instanceof Error ? error.message : 'Batch processing failed');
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


  const analytics = useMemo(() => {
    const text = analyticsText.trim();
    if (!text) return { words: 0, characters: 0, sentences: 0, paragraphs: 0, avgWords: 0, readingMinutes: 0, longWords: 0, readability: 0 };
    const words = text.match(/[\p{L}\p{N}]+(?:['’][\p{L}]+)?/gu) || [];
    const sentences = text.split(/[.!?]+\s+/).map(x => x.trim()).filter(Boolean);
    const paragraphs = text.split(/\n\s*\n/).map(x => x.trim()).filter(Boolean);
    const syllables = (word: string) => {
      const clean = word.toLowerCase().replace(/[^a-z]/g, '');
      const groups = clean.match(/[aeiouy]+/g);
      let count = groups ? groups.length : 1;
      if (clean.endsWith('e') && count > 1) count--;
      return Math.max(1, count);
    };
    const sentenceCount = Math.max(1, sentences.length);
    const score = 206.835 - 1.015 * (words.length / sentenceCount) - 84.6 * (words.reduce((sum, word) => sum + syllables(word), 0) / Math.max(1, words.length));
    return { words: words.length, characters: text.length, sentences: sentences.length, paragraphs: paragraphs.length, avgWords: Math.round(words.length / sentenceCount * 10) / 10, readingMinutes: Math.max(1, Math.ceil(words.length / 220)), longWords: words.filter(word => word.length >= 7).length, readability: Math.round(score * 10) / 10 };
  }, [analyticsText]);

  const comparison = useMemo(() => {
    const before = source.trim().split(/\s+/).filter(Boolean);
    const after = comparisonText.trim().split(/\s+/).filter(Boolean);
    const beforeSet = new Set(before.map(x => x.toLowerCase()));
    const afterSet = new Set(after.map(x => x.toLowerCase()));
    return { before: before.length, after: after.length, added: after.filter(x => !beforeSet.has(x.toLowerCase())).length, removed: before.filter(x => !afterSet.has(x.toLowerCase())).length, change: before.length ? Math.round((after.length - before.length) / before.length * 100) : 0 };
  }, [source, comparisonText]);

  function saveDraftLocally() {
    try { window.localStorage.setItem('humanizer-academic-draft', JSON.stringify({ source, output, savedAt: new Date().toISOString() })); setDraftSaved(true); }
    catch { setWarnings(['The browser could not save this draft locally.']); }
  }

  function restoreDraftLocally() {
    try {
      const raw = window.localStorage.getItem('humanizer-academic-draft');
      if (!raw) { setWarnings(['No locally saved Academic Studio draft was found in this browser.']); return; }
      const saved = JSON.parse(raw);
      setSource(String(saved.source || '')); setOutput(String(saved.output || '')); setDraftSaved(false);
    } catch { setWarnings(['The locally saved draft could not be read.']); }
  }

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
        <h3 className="font-bold text-lg">Writing analytics and readability</h3>
        <p className="text-xs text-slate-500">Local analysis · text is not uploaded for these metrics.</p>
        <textarea value={analyticsText} onChange={e => setAnalyticsText(e.target.value)} placeholder="Paste text to analyse..." className="min-h-24 w-full rounded-lg border p-3 text-sm" />
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">{[['Words',analytics.words],['Characters',analytics.characters],['Sentences',analytics.sentences],['Paragraphs',analytics.paragraphs],['Avg. words/sentence',analytics.avgWords],['Reading time',analytics.readingMinutes+' min']].map(([label,value]) => <div key={String(label)} className="rounded-lg bg-slate-50 p-3"><p className="text-xs text-slate-500">{label}</p><p className="mt-1 text-lg font-semibold">{value}</p></div>)}</div>
        <p className="text-xs text-slate-500">Estimated Flesch Reading Ease: {analytics.readability} · Long words (7+ characters): {analytics.longWords}. Approximate English-language indicator only.</p>
        <div className="flex flex-wrap gap-2"><button onClick={() => setAnalyticsText(source)} className="rounded-full border px-3 py-2 text-xs">Analyse editor text</button><button onClick={() => setAnalyticsText(output)} disabled={!output} className="rounded-full border px-3 py-2 text-xs disabled:opacity-40">Analyse generated text</button><button onClick={() => setAnalyticsText('')} className="rounded-full border px-3 py-2 text-xs">Clear</button></div>
        <h3 className="font-bold text-lg mt-5">Draft comparison and local save</h3>
        <textarea value={comparisonText} onChange={e => setComparisonText(e.target.value)} placeholder="Paste revised text to compare with the editor draft..." className="min-h-24 w-full rounded-lg border p-3 text-sm" />
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">{[['Original words',comparison.before],['Revised words',comparison.after],['New unique words',comparison.added],['Removed unique words',comparison.removed]].map(([label,value]) => <div key={String(label)} className="rounded-lg bg-slate-50 p-3"><p className="text-xs text-slate-500">{label}</p><p className="text-lg font-semibold">{value}</p></div>)}</div>
        <p className="text-xs text-slate-500">Word-count change: {comparison.change > 0 ? '+' : ''}{comparison.change}%. Unique-word counts are approximate and do not represent semantic changes.</p>
        <div className="flex flex-wrap gap-2"><button onClick={() => setComparisonText(output)} disabled={!output} className="rounded-full border px-3 py-2 text-xs disabled:opacity-40">Compare generated result</button><button onClick={() => { setSource(comparisonText); setComparisonText(''); }} disabled={!comparisonText.trim()} className="rounded-full border px-3 py-2 text-xs disabled:opacity-40">Use revised text</button><button onClick={saveDraftLocally} className="rounded-full bg-[#0F3C65] px-3 py-2 text-xs text-white">Save in this browser</button><button onClick={restoreDraftLocally} className="rounded-full border px-3 py-2 text-xs">Restore local draft</button><span className="self-center text-xs text-slate-500">{draftSaved ? 'Saved in this browser.' : 'Browser-specific local save.'}</span></div>
        <h3 className="font-bold text-lg">Research document library</h3>
        <div className="flex flex-wrap items-center gap-2 rounded-lg bg-slate-50 p-3">
          <label className="text-xs font-semibold">Batch operation<select value={batchOperation} onChange={e => setBatchOperation(e.target.value as 'extract' | 'rewrite')} className="ml-2 rounded border p-2 text-xs"><option value="extract">Extract text</option><option value="rewrite">Academic rewrite (rule-based)</option></select></label>
          <label className="text-xs font-semibold">Select multiple documents<input type="file" multiple accept=".txt,.md,.docx,.pdf" onChange={e => void uploadBatch(e.target.files)} className="ml-2 max-w-full text-xs" /></label>
        </div>
        <p className="text-sm text-slate-600">Import supported documents, open extracted text in the editor, and export saved documents. Batch rewriting uses the deterministic academic engine; it does not run task-specific instructions or use Ollama.</p>
        {batchResults.length > 0 && <div className="rounded-lg border p-3 space-y-2"><p className="text-xs font-semibold">Batch processing results</p>{batchResults.map((item, index) => <div key={`${item.filename}-${index}`} className="flex flex-wrap justify-between gap-2 text-xs"><span className="min-w-0 break-all">{item.filename}</span><span className={item.status === 'ok' ? 'text-green-700' : 'text-red-700'}>{item.status === 'ok' ? `Imported · ${item.word_count ?? 0} words` : `Failed · ${item.error || 'Unknown error'}`}</span></div>)}</div>}
        <div className="flex flex-wrap items-center gap-3"><input type="file" accept=".txt,.md,.docx,.pdf" onChange={e => void uploadDocument(e.target.files?.[0])} className="max-w-full text-sm" /><button onClick={() => void loadDocuments()} className="rounded-full border px-3 py-2 text-xs">Refresh library</button><span className="text-xs text-slate-500">{docBusy ? 'Processing…' : docMessage}</span></div>
        {docs.length ? <div className="divide-y rounded-xl border">{docs.map((doc, i) => <div key={doc.id || i} className="flex flex-wrap items-center justify-between gap-2 p-3"><div className="min-w-0"><p className="truncate text-sm font-medium">{String(doc.filename || doc.name || doc.id || 'Document')}</p><p className="text-xs text-slate-500">{String(doc.created_at || '')}</p></div><div className="flex flex-wrap gap-2"><button onClick={() => doc.id && void openDocument(doc.id)} className="text-xs font-semibold text-[#0F3C65]">Open in editor</button>{(['txt','docx','pdf'] as const).map(format => <a key={format} href={`/api/v1/documents/${encodeURIComponent(doc.id)}/export?format=${format}`} className="text-xs text-slate-600 underline">{format.toUpperCase()}</a>)}<button onClick={async () => { if (!doc.id) return; const response = await fetch(`/api/v1/documents/${encodeURIComponent(doc.id)}`, { method: 'DELETE' }); if (response.ok) await loadDocuments(); }} className="text-xs text-red-700">Delete</button></div></div>)}</div> : <p className="text-xs text-slate-500">No saved documents returned by the API yet.</p>}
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
