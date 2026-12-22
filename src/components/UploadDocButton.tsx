import { useRef, useState } from 'react';
import { Upload } from 'lucide-react';

export const DOCUMENT_TYPES = '.doc,.docx,.pdf,.txt,.md';

async function readDocument(file: File): Promise<string> {
  let text: string;
  if (/\.(docx?|pdf)$/i.test(file.name)) {
    // Word and PDF are binary formats, so the Python service extracts the text.
    const form = new FormData();
    form.append('file', file);
    form.append('ocr', 'true');
    const response = await fetch('/api/v1/documents/extract', { method: 'POST', body: form });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      throw new Error(data?.detail || 'The document service is unavailable. Check that the Python API is running.');
    }
    text = String(data.text);
  } else {
    text = await file.text();
  }
  return text.replace(/\r\n?/g, '\n');
}

/** Opens a Word, PDF or text file and hands its text to the current editor. */
export default function UploadDocButton({
  onText,
  onNotice,
  disabled = false,
  label = 'Upload Doc',
}: {
  onText: (text: string) => void;
  onNotice: (message: string) => void;
  disabled?: boolean;
  label?: string;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);

  const open = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    setBusy(true);
    onNotice('');
    try {
      onText(await readDocument(file));
    } catch (error) {
      onNotice(`Could not open ${file.name}: ${error instanceof Error ? error.message : 'unknown error'}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <input ref={inputRef} type="file" accept={DOCUMENT_TYPES} onChange={open} className="hidden" aria-label={label} />
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        disabled={disabled || busy}
        title="Upload a Word (.doc, .docx), PDF, .txt or .md file"
        className="inline-flex items-center gap-1 text-xs font-medium text-[#4B5563] hover:text-[#111827] px-2.5 py-1.5 rounded-md hover:bg-[#F3F4F6] transition cursor-pointer disabled:opacity-50 disabled:cursor-wait"
      >
        <Upload className="w-3.5 h-3.5" />
        <span>{busy ? 'Reading…' : label}</span>
      </button>
    </>
  );
}
