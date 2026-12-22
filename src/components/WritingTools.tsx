import { useEffect, useMemo, useRef, useState } from 'react';
import { AlignLeft, Bot, Check, CheckCircle2, Copy, Sparkles, X } from 'lucide-react';
import UploadDocButton from './UploadDocButton';

type ToolProps = {
  text: string;
  /** Sets the shared editor text; every tool in the app reads the same draft. */
  onText: (text: string) => void;
  onNotice: (message: string) => void;
  /** 'English (UK)' or 'English (US)', from the writing settings. */
  language: string;
};

type Dialect = 'any' | 'en-GB' | 'en-US';

const CARD = 'bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm';
const PRIMARY = 'bg-[#0F3C65] hover:bg-[#0B2E4E] disabled:opacity-50 text-white text-sm font-semibold px-6 py-2 rounded-full transition cursor-pointer disabled:cursor-not-allowed';
const SMALL = 'inline-flex items-center gap-1 text-xs font-semibold px-3 py-1.5 rounded-full border border-[#D1D5DB] bg-white hover:bg-[#F3F4F6] text-[#374151] transition cursor-pointer disabled:opacity-50';
const AREA = 'w-full min-h-[180px] border border-[#E5E7EB] rounded-xl p-3 text-sm leading-relaxed focus:outline-none focus:border-[#0F3C65]';

const dialectOf = (language: string): Dialect => (language === 'English (US)' ? 'en-US' : 'en-GB');

async function post<T>(url: string, body: unknown, failure: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch {
    throw new Error(`${failure} Check that the Python API is running.`);
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) throw new Error(typeof data?.detail === 'string' ? data.detail : `${failure} Check that the Python API is running.`);
  return data as T;
}

/** Python counts characters, JavaScript counts UTF-16 units; emoji make them differ. */
function positionMap(text: string): (index: number) => number {
  if (!/[\uD800-\uDBFF]/.test(text)) return (index) => index;
  const units: number[] = [];
  let at = 0;
  for (const character of text) {
    units.push(at);
    at += character.length;
  }
  units.push(at);
  return (index) => units[Math.min(index, units.length - 1)];
}

function CopyButton({ text, onNotice, label = 'Copy' }: { text: string; onNotice: (message: string) => void; label?: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      onNotice('Your browser blocked copying. Select the text and copy it yourself.');
    }
  };
  return (
    <button type="button" onClick={copy} className={SMALL}>
      {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
      {copied ? 'Copied' : label}
    </button>
  );
}

function Stat({ label, value, hint }: { label: string; value: string | number; hint?: string }) {
  return (
    <div className="p-3 rounded-xl bg-[#F8F9FA] border border-[#E5E7EB]">
      <div className="text-xs text-[#6B7280]">{label}</div>
      <div className="text-lg font-bold text-[#111827] leading-tight mt-0.5">{value}</div>
      {hint && <div className="text-[11px] text-[#6B7280] mt-0.5">{hint}</div>}
    </div>
  );
}

const words = (value: number) => `${value.toLocaleString()} ${value === 1 ? 'word' : 'words'}`;

/* ------------------------------------------------------------------------ */
/* Grammar Checker                                                          */
/* ------------------------------------------------------------------------ */

type GrammarIssue = {
  id: number;
  offset: number;
  length: number;
  category: string;
  rule_id: string;
  message: string;
  replacements: string[];
  auto: boolean;
  severity: 'error' | 'suggestion';
  text: string;
};

type GrammarReport = {
  issue_count: number;
  error_count: number;
  suggestion_count: number;
  categories: Record<string, number>;
  issues: GrammarIssue[];
  corrected: string;
  fixes_applied: number;
  score: number;
  dictionary: boolean;
  readability: { words: number; sentences: number; grade: number | null; level: string; average_sentence_words: number };
};

const CATEGORY: Record<string, { label: string; mark: string; dot: string }> = {
  spelling: { label: 'Spelling', mark: 'bg-[#FDECEC] border-[#DC2626]', dot: 'bg-[#DC2626]' },
  grammar: { label: 'Grammar', mark: 'bg-[#FFF1E0] border-[#EA580C]', dot: 'bg-[#EA580C]' },
  word_choice: { label: 'Word choice', mark: 'bg-[#F0EEFF] border-[#6C5CE7]', dot: 'bg-[#6C5CE7]' },
  punctuation: { label: 'Punctuation', mark: 'bg-[#E6F4FF] border-[#0284C7]', dot: 'bg-[#0284C7]' },
  capitalization: { label: 'Capital letters', mark: 'bg-[#E7F8F0] border-[#059669]', dot: 'bg-[#059669]' },
  style: { label: 'Style', mark: 'bg-[#FFF9DB] border-[#CA8A04]', dot: 'bg-[#CA8A04]' },
};
const categoryOf = (key: string) => CATEGORY[key] ?? CATEGORY.style;

const DICTIONARY_KEY = 'humanizer-ignored-words';
function savedWords(): string[] {
  try {
    const value = JSON.parse(localStorage.getItem(DICTIONARY_KEY) || '[]');
    return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : [];
  } catch {
    return [];
  }
}

export function GrammarChecker({ text, onText, onNotice, language }: ToolProps) {
  const [dialect, setDialect] = useState<Dialect>(dialectOf(language));
  const [style, setStyle] = useState(true);
  const [ignored, setIgnored] = useState<string[]>(savedWords);
  const [checked, setChecked] = useState<{ text: string; report: GrammarReport } | null>(null);
  const [active, setActive] = useState<number | null>(null);
  const [filter, setFilter] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [previous, setPrevious] = useState<string | null>(null);
  const request = useRef(0);

  useEffect(() => setDialect(dialectOf(language)), [language]);
  useEffect(() => {
    try {
      localStorage.setItem(DICTIONARY_KEY, JSON.stringify(ignored));
    } catch {
      // Private browsing: the list lasts until the page is closed.
    }
  }, [ignored]);

  const check = async (value: string, options: { dialect?: Dialect; style?: boolean; ignored?: string[] } = {}) => {
    if (!value.trim()) {
      setChecked(null);
      return;
    }
    const ticket = ++request.current;
    setBusy(true);
    onNotice('');
    try {
      const report = await post<GrammarReport>('/api/v1/grammar/check', {
        text: value, dialect: options.dialect ?? dialect, style: options.style ?? style, ignore: options.ignored ?? ignored,
      }, 'Grammar check failed.');
      if (ticket !== request.current) return; // a newer check has started
      setChecked({ text: value, report });
      setActive(null);
      setFilter((current) => (current && report.categories[current] ? current : null));
    } catch (error) {
      if (ticket === request.current) onNotice(error instanceof Error ? error.message : 'Grammar check failed.');
    } finally {
      if (ticket === request.current) setBusy(false);
    }
  };

  const change = (value: string) => {
    setPrevious(text);
    onText(value);
    void check(value);
  };

  const report = checked?.report;
  const stale = Boolean(checked && checked.text !== text);
  const toUnits = useMemo(() => positionMap(checked?.text ?? ''), [checked]);
  const visible = report ? report.issues.filter((issue) => !filter || issue.category === filter) : [];

  const replace = (issue: GrammarIssue, value: string) => {
    if (!checked || stale) return;
    const start = toUnits(issue.offset);
    const end = toUnits(issue.offset + issue.length);
    change(checked.text.slice(0, start) + value + checked.text.slice(end));
  };

  const ignore = (issue: GrammarIssue) => {
    const next = [...new Set([...ignored, issue.text.trim().toLowerCase()])];
    setIgnored(next);
    void check(text, { ignored: next });
  };

  const annotated = useMemo(() => {
    if (!checked) return [];
    const parts: { text: string; issue: GrammarIssue | null }[] = [];
    let cursor = 0;
    for (const issue of checked.report.issues) {
      const start = toUnits(issue.offset);
      const end = toUnits(issue.offset + issue.length);
      // A note about a whole sentence is listed but not painted over its words.
      if (start < cursor || end <= start || issue.length > 60) continue;
      if (start > cursor) parts.push({ text: checked.text.slice(cursor, start), issue: null });
      parts.push({ text: checked.text.slice(start, end), issue });
      cursor = end;
    }
    if (cursor < checked.text.length) parts.push({ text: checked.text.slice(cursor), issue: null });
    return parts;
  }, [checked, toUnits]);

  useEffect(() => {
    if (active === null) return;
    document.getElementById(`grammar-issue-${active}`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [active]);

  return (
    <div className="max-w-6xl mx-auto space-y-4">
      <div className={CARD}>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h2 className="font-bold text-lg text-[#111827] flex items-center gap-2">
            <CheckCircle2 className="w-5 h-5 text-[#0F3C65]" />
            Grammar Checker
          </h2>
          <div className="flex flex-wrap items-center gap-3 text-xs text-[#374151]">
            <label className="flex items-center gap-1.5">
              Spelling
              <select
                value={dialect}
                onChange={(event) => {
                  const next = event.target.value as Dialect;
                  setDialect(next);
                  if (checked) void check(text, { dialect: next });
                }}
                className="border border-[#D1D5DB] rounded-md px-2 py-1 bg-white"
              >
                <option value="en-GB">British</option>
                <option value="en-US">American</option>
                <option value="any">Accept both</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={style}
                onChange={(event) => {
                  setStyle(event.target.checked);
                  if (checked) void check(text, { style: event.target.checked });
                }}
              />
              Style tips
            </label>
          </div>
        </div>
        <textarea
          value={text}
          onChange={(event) => onText(event.target.value)}
          spellCheck={false}
          aria-label="Text to check"
          placeholder="Paste text to check spelling, grammar, word choice, punctuation and style..."
          className={AREA}
        />
        <div className="mt-3 flex justify-between items-center gap-2">
          <UploadDocButton onText={(value) => { onText(value); setChecked(null); }} onNotice={onNotice} disabled={busy} />
          <button type="button" onClick={() => check(text)} disabled={!text.trim() || busy} className={PRIMARY}>
            {busy ? 'Checking...' : 'Check Grammar'}
          </button>
        </div>
      </div>

      {report && checked && (
        <div className={`${CARD} space-y-4`}>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <Stat label="Accuracy score" value={`${report.score}/100`} hint="Based on mistakes per 100 words" />
            <Stat label="Mistakes" value={report.error_count} hint={`${report.suggestion_count} style ${report.suggestion_count === 1 ? 'suggestion' : 'suggestions'}`} />
            <Stat label="Reading level" value={report.readability.level} hint={report.readability.grade === null ? undefined : `US grade ${report.readability.grade}`} />
            <Stat label="Length" value={words(report.readability.words)} hint={`${report.readability.average_sentence_words} per sentence`} />
          </div>
          {!report.dictionary && (
            <p className="text-xs text-[#92400E] bg-[#FFFBEB] border border-[#FDE68A] rounded-lg px-3 py-2">
              Only common misspellings are checked. Run <code>pip install pyspellchecker</code> and restart the API for the full dictionary.
            </p>
          )}
          {stale && (
            <p className="text-xs text-[#92400E] bg-[#FFFBEB] border border-[#FDE68A] rounded-lg px-3 py-2">
              You edited the text after this check. Check again to update the results.
            </p>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {Object.entries(report.categories).map(([key, count]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={filter === key}
                  onClick={() => setFilter(filter === key ? null : key)}
                  className={`inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full border cursor-pointer ${filter === key ? 'border-[#0F3C65] bg-[#EAF1F8] font-semibold' : 'border-[#E5E7EB] bg-white hover:bg-[#F9FAFB]'}`}
                >
                  <span className={`w-2 h-2 rounded-full ${categoryOf(key).dot}`} />
                  {categoryOf(key).label} {count}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2">
              {previous !== null && (
                <button type="button" onClick={() => { const back = previous; setPrevious(null); onText(back); void check(back); }} className={SMALL} disabled={busy}>
                  Undo
                </button>
              )}
              <CopyButton text={text} onNotice={onNotice} />
              {report.fixes_applied > 0 && (
                <button type="button" onClick={() => change(report.corrected)} disabled={stale || busy} className={`${PRIMARY} !text-xs !px-4 !py-1.5`} title="Applies only the fixes with one clear answer">
                  Fix All ({report.fixes_applied})
                </button>
              )}
            </div>
          </div>

          {report.issue_count === 0 ? (
            <p className="text-sm text-[#166534] bg-[#F0FDF4] border border-[#BBF7D0] rounded-xl px-4 py-3">
              No mistakes found. The checker works from rules and a dictionary, so give important text one last read.
            </p>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(0,22rem)] gap-4 items-start">
              <div className="rounded-xl border border-[#E5E7EB] p-4 text-[15px] leading-loose text-[#1F2937] whitespace-pre-wrap break-words max-h-[32rem] overflow-y-auto" aria-label="Checked text">
                {annotated.map((part, index) =>
                  part.issue === null || (filter && part.issue.category !== filter) ? (
                    <span key={index}>{part.text}</span>
                  ) : (
                    <button
                      key={index}
                      type="button"
                      onClick={() => setActive(part.issue!.id)}
                      title={part.issue.message}
                      className={`inline rounded-sm border-b-2 px-0.5 whitespace-pre-wrap text-left cursor-pointer ${categoryOf(part.issue.category).mark} ${active === part.issue.id ? 'ring-2 ring-[#0F3C65]' : ''}`}
                    >
                      {part.text}
                    </button>
                  ))}
              </div>
              <ul className="space-y-2 max-h-[32rem] overflow-y-auto pr-1" aria-label="Issues">
                {visible.map((issue) => (
                  <li
                    key={issue.id}
                    id={`grammar-issue-${issue.id}`}
                    onClick={() => setActive(issue.id)}
                    className={`rounded-xl border p-3 text-xs cursor-pointer ${active === issue.id ? 'border-[#0F3C65] bg-[#F5F9FD]' : 'border-[#E5E7EB]'}`}
                  >
                    <div className="flex items-center gap-1.5 font-semibold text-[#111827]">
                      <span className={`w-2 h-2 rounded-full ${categoryOf(issue.category).dot}`} />
                      {categoryOf(issue.category).label}
                      {issue.severity === 'suggestion' && <span className="font-normal text-[#6B7280]">optional</span>}
                    </div>
                    <p className="mt-1 text-[#4B5563] leading-relaxed">{issue.message}</p>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {issue.replacements.slice(0, 4).map((value, index) => (
                        <button
                          key={`${value}-${index}`}
                          type="button"
                          disabled={stale || busy}
                          onClick={(event) => { event.stopPropagation(); replace(issue, value); }}
                          className="px-2.5 py-1 rounded-md bg-[#0F3C65] text-white font-semibold cursor-pointer disabled:opacity-50"
                        >
                          {issue.rule_id === 'MISSING_STOP' ? 'Add full stop' : value.trim() ? value.trim() : issue.text.trim() ? `Remove “${issue.text.trim()}”` : 'Fix spacing'}
                        </button>
                      ))}
                      {issue.category === 'spelling' && issue.text.trim() && (
                        <button type="button" disabled={busy} onClick={(event) => { event.stopPropagation(); ignore(issue); }} className="px-2.5 py-1 rounded-md border border-[#D1D5DB] text-[#374151] cursor-pointer">
                          Ignore word
                        </button>
                      )}
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {ignored.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 text-xs text-[#6B7280] px-1">
          Ignored words:
          {ignored.map((word) => (
            <span key={word} className="inline-flex items-center gap-1 bg-white border border-[#E5E7EB] rounded-full px-2 py-0.5 text-[#374151]">
              {word}
              <button
                type="button"
                aria-label={`Stop ignoring ${word}`}
                className="cursor-pointer"
                onClick={() => {
                  const next = ignored.filter((item) => item !== word);
                  setIgnored(next);
                  if (checked) void check(text, { ignored: next });
                }}
              >
                <X className="w-3 h-3" />
              </button>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------------ */
/* Summarizer                                                               */
/* ------------------------------------------------------------------------ */

type Summary = {
  summary: string;
  bullets: string[];
  keywords: { word: string; count: number }[] | string[];
  original_words: number;
  summary_words: number;
  original_sentences: number;
  summary_sentences: number;
  reduction: number;
  note: string;
};
type SummaryLength = 'short' | 'medium' | 'detailed';

export function Summarizer({ text, onText, onNotice }: ToolProps) {
  const [length, setLength] = useState<SummaryLength>('medium');
  const [focus, setFocus] = useState('');
  const [view, setView] = useState<'paragraph' | 'bullets'>('paragraph');
  const [result, setResult] = useState<Summary | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async (options: { length?: SummaryLength; focus?: string } = {}) => {
    if (!text.trim()) return;
    setBusy(true);
    onNotice('');
    try {
      setResult(await post<Summary>('/api/v1/summarize', {
        text, length: options.length ?? length, focus: options.focus ?? focus,
      }, 'Summarization failed.'));
    } catch (error) {
      onNotice(error instanceof Error ? error.message : 'Summarization failed.');
    } finally {
      setBusy(false);
    }
  };

  const keywords = (result?.keywords ?? []).map((item) => (typeof item === 'string' ? item : item.word));
  const output = result ? (view === 'bullets' ? result.bullets.map((line) => `• ${line}`).join('\n') : result.summary) : '';

  return (
    <div className="max-w-5xl mx-auto space-y-4">
      <div className={CARD}>
        <div className="flex items-center justify-between mb-3 flex-wrap gap-2">
          <h2 className="font-bold text-lg text-[#111827] flex items-center gap-2">
            <AlignLeft className="w-5 h-5 text-[#0F3C65]" />
            Summarizer
          </h2>
          <div className="flex items-center gap-1 bg-[#F3F4F6] p-1 rounded-full" role="group" aria-label="Summary length">
            {(['short', 'medium', 'detailed'] as const).map((value) => (
              <button
                key={value}
                type="button"
                aria-pressed={length === value}
                onClick={() => { setLength(value); if (result) void run({ length: value }); }}
                className={`px-3 py-1 rounded-full text-xs font-semibold capitalize cursor-pointer ${length === value ? 'bg-white text-[#0F3C65] shadow-xs' : 'text-[#6B7280]'}`}
              >
                {value}
              </button>
            ))}
          </div>
        </div>
        <textarea
          value={text}
          onChange={(event) => onText(event.target.value)}
          aria-label="Text to summarize"
          placeholder="Paste an article, chapter or report to summarize..."
          className={AREA}
        />
        <input
          value={focus}
          onChange={(event) => setFocus(event.target.value)}
          onKeyDown={(event) => { if (event.key === 'Enter') void run(); }}
          maxLength={200}
          aria-label="Focus"
          placeholder="Optional: focus on a topic, e.g. privacy or cost"
          className="mt-2 w-full border border-[#E5E7EB] rounded-xl px-3 py-2 text-sm focus:outline-none focus:border-[#0F3C65]"
        />
        <div className="mt-3 flex justify-between items-center gap-2">
          <UploadDocButton onText={(value) => { onText(value); setResult(null); }} onNotice={onNotice} disabled={busy} />
          <button type="button" onClick={() => run()} disabled={!text.trim() || busy} className={PRIMARY}>
            {busy ? 'Summarizing...' : 'Summarize'}
          </button>
        </div>
      </div>

      {result && (
        <div className={`${CARD} space-y-4`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs text-[#6B7280]">
              {words(result.original_words)} → <b className="text-[#111827]">{words(result.summary_words)}</b>
              {result.reduction > 0 && ` (${result.reduction}% shorter)`} · {result.summary_sentences} of {result.original_sentences} sentences
            </div>
            <div className="flex items-center gap-2">
              <button type="button" onClick={() => setView(view === 'bullets' ? 'paragraph' : 'bullets')} className={SMALL}>
                {view === 'bullets' ? 'Show as paragraph' : 'Show as bullets'}
              </button>
              <CopyButton text={output} onNotice={onNotice} />
            </div>
          </div>
          {!result.summary ? null : view === 'bullets' ? (
            <ul className="list-disc pl-5 space-y-1.5 text-sm leading-relaxed text-[#1F2937]">
              {result.bullets.map((line, index) => <li key={index}>{line}</li>)}
            </ul>
          ) : (
            <p className="text-sm leading-relaxed text-[#1F2937] whitespace-pre-wrap">{result.summary}</p>
          )}
          {keywords.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-xs text-[#6B7280]">
              Key terms (click to focus):
              {keywords.map((word) => (
                <button
                  key={word}
                  type="button"
                  aria-pressed={focus === word}
                  onClick={() => { const next = focus === word ? '' : word; setFocus(next); void run({ focus: next }); }}
                  className={`px-2.5 py-1 rounded-full border cursor-pointer ${focus === word ? 'border-[#0F3C65] bg-[#EAF1F8] text-[#0F3C65] font-semibold' : 'border-[#E5E7EB] text-[#374151] hover:bg-[#F9FAFB]'}`}
                >
                  {word}
                </button>
              ))}
            </div>
          )}
          <p className="text-xs text-[#6B7280]">{result.note}</p>
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------------ */
/* Writing Assistant                                                        */
/* ------------------------------------------------------------------------ */

type Suggestion = {
  area: string;
  priority: number;
  title: string;
  detail: string;
  offset?: number;
  length?: number;
  quote?: string;
  replacement?: string;
};
type Review = {
  overall: number;
  scores: Record<string, number>;
  tone: { label: string; formality: number };
  suggestions: Suggestion[];
  strengths: string[];
  stats: { words: number; sentences: number; level: string; grade: number | null };
  reading_time_sec: number;
};
type Audience = 'general' | 'academic' | 'business';

const minutes = (seconds: number) => (seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${seconds % 60 ? `${seconds % 60} s` : ''}`.trim());
const barColour = (score: number) => (score >= 80 ? 'bg-[#059669]' : score >= 60 ? 'bg-[#CA8A04]' : 'bg-[#DC2626]');

export function WritingAssistant({ text, onText, onNotice, language, onOpenGrammar }: ToolProps & { onOpenGrammar: () => void }) {
  const [audience, setAudience] = useState<Audience>('general');
  const [checked, setChecked] = useState<{ text: string; review: Review } | null>(null);
  const [busy, setBusy] = useState(false);
  const editor = useRef<HTMLTextAreaElement | null>(null);

  const run = async (value: string, target: Audience = audience) => {
    if (!value.trim()) return;
    setBusy(true);
    onNotice('');
    try {
      const review = await post<Review>('/api/v1/writing/review', { text: value, audience: target, dialect: dialectOf(language) }, 'Writing analysis failed.');
      setChecked({ text: value, review });
    } catch (error) {
      onNotice(error instanceof Error ? error.message : 'Writing analysis failed.');
    } finally {
      setBusy(false);
    }
  };

  const review = checked?.review;
  const stale = Boolean(checked && checked.text !== text);
  const toUnits = useMemo(() => positionMap(checked?.text ?? ''), [checked]);

  const range = (item: Suggestion): [number, number] => [toUnits(item.offset ?? 0), toUnits((item.offset ?? 0) + (item.length ?? 0))];
  const show = (item: Suggestion) => {
    const node = editor.current;
    if (!node || stale) return;
    const [start, end] = range(item);
    node.focus();
    // Put the cursor at the start first, so the browser scrolls to it.
    node.setSelectionRange(start, start);
    node.blur();
    node.focus();
    node.setSelectionRange(start, end);
    node.scrollIntoView({ block: 'center', behavior: 'smooth' });
  };
  const apply = (item: Suggestion) => {
    if (!checked || stale || item.replacement === undefined) return;
    const [start, end] = range(item);
    const next = checked.text.slice(0, start) + item.replacement + checked.text.slice(end);
    onText(next);
    void run(next);
  };

  return (
    <div className="max-w-5xl mx-auto space-y-4">
      <div className={CARD}>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h2 className="font-bold text-lg text-[#111827] flex items-center gap-2">
            <Bot className="w-5 h-5 text-[#0F3C65]" />
            Writing Assistant
          </h2>
          <label className="flex items-center gap-1.5 text-xs text-[#374151]">
            Written for
            <select
              value={audience}
              onChange={(event) => {
                const next = event.target.value as Audience;
                setAudience(next);
                if (checked) void run(text, next);
              }}
              className="border border-[#D1D5DB] rounded-md px-2 py-1 bg-white"
            >
              <option value="general">General readers</option>
              <option value="academic">Academic work</option>
              <option value="business">Business</option>
            </select>
          </label>
        </div>
        <textarea
          ref={editor}
          value={text}
          onChange={(event) => onText(event.target.value)}
          aria-label="Draft to review"
          placeholder="Paste a draft to score its correctness, clarity, concision and variety..."
          className={AREA}
        />
        <div className="mt-3 flex justify-between items-center gap-2">
          <UploadDocButton onText={(value) => { onText(value); setChecked(null); }} onNotice={onNotice} disabled={busy} />
          <button type="button" onClick={() => run(text)} disabled={!text.trim() || busy} className={PRIMARY}>
            {busy ? 'Analyzing...' : 'Analyze Writing'}
          </button>
        </div>
      </div>

      {review && (
        <div className={`${CARD} space-y-5`}>
          <div className="grid grid-cols-1 sm:grid-cols-[9rem_minmax(0,1fr)] gap-5 items-center">
            <div className="text-center">
              <div className="text-4xl font-bold text-[#0F3C65]">{review.overall}</div>
              <div className="text-xs text-[#6B7280]">overall, out of 100</div>
            </div>
            <div className="space-y-2">
              {Object.entries(review.scores).map(([name, score]) => (
                <div key={name} className="flex items-center gap-3 text-xs">
                  <span className="w-20 capitalize text-[#374151]">{name}</span>
                  <span className="flex-1 h-2 rounded-full bg-[#EEF1F4] overflow-hidden">
                    <span className={`block h-full rounded-full ${barColour(score)}`} style={{ width: `${score}%` }} />
                  </span>
                  <span className="w-7 text-right font-semibold text-[#111827]">{score}</span>
                </div>
              ))}
            </div>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <Stat label="Tone" value={review.tone.label} hint={`Formality ${review.tone.formality}/100`} />
            <Stat label="Reading level" value={review.stats.level} hint={review.stats.grade === null ? undefined : `US grade ${review.stats.grade}`} />
            <Stat label="Length" value={words(review.stats.words)} hint={`${review.stats.sentences} sentences`} />
            <Stat label="Reading time" value={minutes(review.reading_time_sec)} />
          </div>
          {stale && (
            <p className="text-xs text-[#92400E] bg-[#FFFBEB] border border-[#FDE68A] rounded-lg px-3 py-2">
              You edited the text after this review. Analyze again to update it.
            </p>
          )}
          {review.suggestions.length > 0 && (
            <div>
              <div className="text-xs font-semibold text-[#6B7280] mb-2">What to work on, most useful first</div>
              <ul className="space-y-2">
                {review.suggestions.map((item, index) => (
                  <li key={index} className="rounded-xl border border-[#E5E7EB] p-3 text-sm">
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div>
                        <span className="font-semibold text-[#111827]">{item.title}</span>
                        <span className="ml-2 text-[11px] capitalize text-[#6B7280]">{item.area}</span>
                      </div>
                      <div className="flex gap-1.5">
                        {item.area === 'correctness' && <button type="button" onClick={onOpenGrammar} className={SMALL}>Open Grammar Checker</button>}
                        {item.replacement !== undefined && <button type="button" disabled={stale || busy} onClick={() => apply(item)} className={SMALL}>Apply</button>}
                        {item.length ? <button type="button" disabled={stale} onClick={() => show(item)} className={SMALL}>Show me</button> : null}
                      </div>
                    </div>
                    <p className="mt-1 text-xs text-[#4B5563] leading-relaxed">{item.detail}</p>
                    {item.quote && item.replacement === undefined && (
                      <p className="mt-1.5 text-xs text-[#6B7280] border-l-2 border-[#D1D5DB] pl-2 italic">{item.quote}</p>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {review.strengths.length > 0 && (
            <ul className="space-y-1 text-xs text-[#166534]">
              {review.strengths.map((line) => (
                <li key={line} className="flex items-center gap-1.5"><Sparkles className="w-3.5 h-3.5" />{line}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
