import { AlertTriangle, CheckCircle2, Undo2, Wand2 } from 'lucide-react';

export type FlaggedSentence = { index: number; text: string; score: number };

export type SectionRewriteReview = {
  items: {
    index: number;
    original: string;
    rewritten: string;
    score_before: number;
    score_after: number;
    reads_human: boolean;
    changed: boolean;
  }[];
  warnings: string[];
  scoreBefore: number;
  scoreAfter: number | null;
  previousText: string;
};

export const REWRITE_STYLES = [
  { id: 'academic', label: 'Academic' },
  { id: 'human_written', label: 'Human-written' },
  { id: 'formal', label: 'Formal' },
  { id: 'simple', label: 'Simple' },
  { id: 'informal', label: 'Informal' },
] as const;

export type RewriteStyle = (typeof REWRITE_STYLES)[number]['id'];

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`;

/** Controls and results for rewriting the red sentences in the detector's editor. */
export default function SectionRewritePanel({
  flagged,
  selected,
  style,
  review,
  busy,
  disabled,
  onToggle,
  onSelect,
  onStyle,
  onRewrite,
  onUndo,
}: {
  flagged: FlaggedSentence[];
  selected: number[];
  style: RewriteStyle;
  review: SectionRewriteReview | null;
  busy: boolean;
  disabled: boolean;
  onToggle: (index: number) => void;
  onSelect: (indices: number[]) => void;
  onStyle: (style: RewriteStyle) => void;
  onRewrite: () => void;
  onUndo: () => void;
}) {
  const passed = review ? review.items.filter((item) => item.reads_human).length : 0;
  const stuck = review ? review.items.length - passed : 0;
  if (!flagged.length && !review) return null;
  return (
    <div className="mb-3 space-y-3">
      {flagged.length > 0 && (
        <section aria-label="AI-like sentences" className="rounded-xl border border-[#FCA5A5] bg-[#FEF2F2] p-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#991B1B]">
            <AlertTriangle className="w-3.5 h-3.5" />
            {plural(flagged.length, 'AI-like sentence')} highlighted in red
          </div>
          <p className="mt-1 text-[11px] leading-relaxed text-[#7F1D1D]">
            Click a red sentence to select it, or drag across several. Darker red means more AI-like. Only the sentences
            you choose are rewritten.
          </p>
          <div className="mt-2 flex max-h-24 flex-wrap gap-1.5 overflow-y-auto p-0.5">
            {flagged.map(({ index, text, score }) => {
              const active = selected.includes(index);
              return (
                <button
                  key={index}
                  type="button"
                  aria-pressed={active}
                  aria-label={`Sentence ${index + 1}, ${score.toFixed(0)}% AI-like: ${text}`}
                  title={text}
                  onClick={() => onToggle(index)}
                  disabled={disabled}
                  className={`rounded-full border px-2.5 py-1 text-[10px] font-semibold transition cursor-pointer disabled:opacity-50 ${
                    active
                      ? 'border-[#B91C1C] bg-[#B91C1C] text-white'
                      : 'border-[#FCA5A5] bg-white text-[#991B1B] hover:bg-[#FEE2E2]'
                  }`}
                >
                  S{index + 1} · {score.toFixed(0)}%
                </button>
              );
            })}
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => onSelect(selected.length === flagged.length ? [] : flagged.map((item) => item.index))}
              disabled={disabled}
              className="text-[11px] font-semibold text-[#991B1B] underline cursor-pointer disabled:opacity-50"
            >
              {selected.length === flagged.length ? 'Clear selection' : 'Select all'}
            </button>
            <label className="ml-auto flex items-center gap-1.5 text-[11px] font-semibold text-[#374151]">
              Style
              <select
                value={style}
                onChange={(event) => onStyle(event.target.value as RewriteStyle)}
                disabled={disabled}
                className="rounded-lg border border-[#D1D5DB] bg-white px-2 py-1.5 text-xs"
              >
                {REWRITE_STYLES.map((item) => (
                  <option key={item.id} value={item.id}>{item.label}</option>
                ))}
              </select>
            </label>
            <button
              type="button"
              onClick={onRewrite}
              disabled={disabled}
              className="inline-flex items-center gap-1.5 rounded-full bg-[#0F3C65] px-4 py-1.5 text-xs font-semibold text-white transition hover:bg-[#0B2E4E] cursor-pointer disabled:opacity-50"
            >
              <Wand2 className="w-3.5 h-3.5" />
              {busy ? 'Rewriting…' : selected.length ? `Rewrite ${selected.length} selected` : `Rewrite all ${flagged.length}`}
            </button>
          </div>
        </section>
      )}

      {review && (
        <section aria-label="Rewrite results" className="rounded-xl border border-[#E5E7EB] bg-[#F8F9FA] p-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className={`flex items-center gap-1.5 text-xs font-semibold ${stuck ? 'text-[#991B1B]' : 'text-emerald-700'}`}>
              {stuck ? <AlertTriangle className="w-3.5 h-3.5" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
              {passed} of {plural(review.items.length, 'sentence')} no longer marked as AI-like
            </span>
            {review.scoreAfter !== null && (
              <span className="text-[11px] text-[#4B5563]">
                Whole text: {review.scoreBefore.toFixed(0)}% to {review.scoreAfter.toFixed(0)}% AI
              </span>
            )}
            <button
              type="button"
              onClick={onUndo}
              disabled={disabled}
              className="ml-auto inline-flex items-center gap-1 rounded-full border border-[#D1D5DB] bg-white px-3 py-1 text-[11px] font-semibold text-[#374151] cursor-pointer disabled:opacity-50"
            >
              <Undo2 className="w-3 h-3" /> Undo
            </button>
          </div>
          {stuck > 0 && (
            <p className="mt-1.5 text-[11px] leading-relaxed text-[#7F1D1D]">
              {plural(stuck, 'sentence')} could not be brought down far enough. Edit {stuck === 1 ? 'it' : 'them'} in your own
              words, or choose an AI model at the top of the page for stronger rewrites.
            </p>
          )}
          {review.warnings.map((warning) => (
            <p key={warning} className="mt-1.5 text-[11px] text-[#92400E]">{warning}</p>
          ))}
          <ul className="mt-2 max-h-40 space-y-2 overflow-y-auto">
            {review.items.map((item) => (
              <li key={item.index} className="rounded-lg border border-[#E5E7EB] bg-white p-2.5 text-xs leading-relaxed">
                {item.changed ? (
                  <>
                    <p className="text-[#6B7280] line-through decoration-[#FCA5A5]">{item.original}</p>
                    <p className="mt-1 text-[#111827]">{item.rewritten}</p>
                  </>
                ) : (
                  <p className="text-[#111827]">{item.original}</p>
                )}
                <p className={`mt-1 text-[10px] font-semibold ${item.reads_human ? 'text-emerald-700' : 'text-[#B91C1C]'}`}>
                  {item.changed ? `${item.score_before.toFixed(0)}% to ${item.score_after.toFixed(0)}% AI-like` : `Not changed · ${item.score_after.toFixed(0)}% AI-like`}
                  {item.reads_human ? '' : ' · still flagged'}
                </p>
              </li>
            ))}
          </ul>
          <p className="mt-2 text-[10px] leading-relaxed text-[#6B7280]">
            Check that each sentence still says what you mean. Sentences are scored on style alone, so the whole text can
            still read as AI. Other detectors may score it differently.
          </p>
        </section>
      )}
    </div>
  );
}
