import React, { useState, useRef, useEffect } from 'react';
import {
  Sparkles,
  CheckCircle2,
  ShieldCheck,
  FileText,
  AlignLeft,
  Quote,
  Languages,
  Settings,
  User,
  Upload,
  Trash2,
  Copy,
  Check,
  Download,
  BarChart2,
  Columns2,
  Snowflake,
  ClipboardPaste,
  RefreshCw,
  X,
  Eye,
  EyeOff,
  ChevronDown,
  Wand2,
  ScanSearch,
  Bot,
  Briefcase,
  GraduationCap,
  MoreHorizontal,
  ChevronRight,
  Zap,
} from 'lucide-react';
import {
  paraphraseText,
  type ParaphraseMode,
  type ParaphraseResult,
  type ParaphraseToken,
} from './utils/paraphraser';

type SidebarTool =
  | 'Paraphraser'
  | 'AI Detector'
  | 'Writing Assistant'
  | 'Grammar Checker'
  | 'Plagiarism Checker'
  | 'Humanizer Flow'
  | 'Summarizer'
  | 'Citation Generator'
  | 'Translator'
  | 'Editorial Review';

const MODES: { id: ParaphraseMode; label: string; badge?: string }[] = [
  { id: 'Standard', label: 'Standard' },
  { id: 'Fluency', label: 'Fluency' },
  { id: 'Natural', label: 'Natural' },
  { id: 'Formal', label: 'Formal' },
  { id: 'Academic', label: 'Academic' },
  { id: 'Simple', label: 'Simple' },
  { id: 'Creative', label: 'Creative' },
  { id: 'Expand', label: 'Expand' },
  { id: 'Shorten', label: 'Shorten' },
  { id: 'Custom', label: 'Custom' },
];

const LANGUAGES = ['English (US)', 'English (UK)', 'French', 'Spanish', 'German', 'All'];

const SAMPLE_TEXTS = [
  {
    label: 'Academic',
    text: 'Modern technology has made it very easy for people to find information and learn new things. However, it is important to use these digital tools carefully in order to maintain focus and achieve better results in our daily work.',
  },
  {
    label: 'Business',
    text: 'We need to improve our current workflow to help the team work faster and reduce common problems. A good solution will provide clear benefits and allow everyone to understand the main goal.',
  },
];

export default function App() {
  const [activeTool, setActiveTool] = useState<SidebarTool>('Paraphraser');
  const [language, setLanguage] = useState('English (US)');
  const [mode, setMode] = useState<ParaphraseMode>('Standard');
  const [synonymLevel, setSynonymLevel] = useState<number>(2);
  const [inputText, setInputText] = useState('');
  const [result, setResult] = useState<ParaphraseResult | null>(null);
  const [seedOffset, setSeedOffset] = useState(0);
  const [isParaphrasing, setIsParaphrasing] = useState(false);

  // Interactive features
  const [showHighlights, setShowHighlights] = useState(true);
  const [copied, setCopied] = useState(false);
  const [frozenWords, setFrozenWords] = useState<string[]>([]);
  const [freezeInput, setFreezeInput] = useState('');
  const [showFreezeBar, setShowFreezeBar] = useState(false);

  // Popover for clicking a highlighted word
  const [activeToken, setActiveToken] = useState<{
    token: ParaphraseToken;
    rect: DOMRect;
  } | null>(null);

  // Modals
  const [showCompareModal, setShowCompareModal] = useState(false);
  const [showStatsModal, setShowStatsModal] = useState(false);
  const [showModelModal, setShowModelModal] = useState(false);
  const [datasetEntries, setDatasetEntries] = useState<
    { id: string; original: string; humanized: string; createdAt: string }[]
  >([]);
  const [trainOriginal, setTrainOriginal] = useState('');
  const [trainHumanized, setTrainHumanized] = useState('');
  const [trainSavedMsg, setTrainSavedMsg] = useState('');

  // AI Detector, Writing Assistant, Grammar, Summarizer states
  const [toolInput, setToolInput] = useState('');
  const [aiResult, setAiResult] = useState<{
    aiScore: number;
    aiGeneratedScore?: number;
    aiRefinedScore?: number;
    humanScore: number;
    verdict: string;
    triggers?: string[];
    flaggedPhrases?: string[];
    sentences: { text: string; aiProbability: number; reason: string }[];
  } | null>(null);
  const [assistantResult, setAssistantResult] = useState<{
    wordCount: number;
    readingTimeSec: number;
    tone: string;
    clarityScore: number;
    suggestions: string[];
  } | null>(null);
  const [grammarResult, setGrammarResult] = useState<{
    corrected: string;
    issues: { message: string; suggestion: string }[];
    issueCount: number;
  } | null>(null);
  const [summaryResult, setSummaryResult] = useState<{
    summary: string;
    bullets: string[];
  } | null>(null);
  const [summaryLength, setSummaryLength] = useState<'short' | 'medium' | 'detailed'>('short');
  const [targetLanguage, setTargetLanguage] = useState('French');
  const [translationResult, setTranslationResult] = useState('');
  const [academicScan, setAcademicScan] = useState<any>(null);
  const [patternItems, setPatternItems] = useState<any[]>([]);
  const [sentenceRevisions, setSentenceRevisions] = useState<Record<string, string>>({});
  const [editorialMode, setEditorialMode] = useState('clarity');
  const [editorialBusy, setEditorialBusy] = useState<string | null>(null);
  const [editorialError, setEditorialError] = useState('');
  const [plagiarismSourceName, setPlagiarismSourceName] = useState('Reference source');
  const [plagiarismSourceText, setPlagiarismSourceText] = useState('');
  const [plagiarismResult, setPlagiarismResult] = useState<any>(null);
  const [citationAuthor, setCitationAuthor] = useState('');
  const [citationTitle, setCitationTitle] = useState('');
  const [citationYear, setCitationYear] = useState('');
  const [citationPublisher, setCitationPublisher] = useState('');
  const [citationUrl, setCitationUrl] = useState('');
  const [citationStyle, setCitationStyle] = useState('APA 7');
  const [citationResult, setCitationResult] = useState('');
  const [toolLoading, setToolLoading] = useState(false);
  const [showRewriteMenu, setShowRewriteMenu] = useState(false);
  const [showMoreModes, setShowMoreModes] = useState(false);
  const [ollamaStatus, setOllamaStatus] = useState<{ connected: boolean; activeModel: string }>({
    connected: false,
    activeModel: 'local-engine',
  });

  useEffect(() => {
    fetch('/api/ollama/status')
      .then((r) => r.json())
      .then((data) => setOllamaStatus({ connected: !!data.connected, activeModel: data.activeModel || 'local-engine' }))
      .catch(() => {});
  }, []);

  const loadDataset = async () => {
    try {
      const r = await fetch('/api/dataset');
      const data = await r.json();
      setDatasetEntries(data.entries || []);
    } catch {}
  };

  const saveTrainingPair = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!trainOriginal.trim() || !trainHumanized.trim()) return;
    const r = await fetch('/api/dataset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ original: trainOriginal, humanized: trainHumanized }),
    });
    if (r.ok) {
      setTrainOriginal('');
      setTrainHumanized('');
      setTrainSavedMsg('Saved to local dataset!');
      setTimeout(() => setTrainSavedMsg(''), 2500);
      loadDataset();
    }
  };

  const fileInputRef = useRef<HTMLInputElement>(null);

  const runParaphrase = async (
    textToUse = inputText,
    modeToUse = mode,
    levelToUse = synonymLevel,
    offset = seedOffset
  ) => {
    if (!textToUse.trim()) {
      setResult(null);
      return;
    }
    setIsParaphrasing(true);
    setActiveToken(null);
    try {
      const resp = await fetch('/api/paraphrase', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: textToUse,
          mode: modeToUse,
          synonymLevel: levelToUse,
          frozenWords,
          seedOffset: offset,
        }),
      });
      if (!resp.ok) throw new Error('API error');
      const res: ParaphraseResult = await resp.json();
      setResult(res);
    } catch {
      const res = paraphraseText(textToUse, modeToUse, levelToUse, frozenWords, offset);
      setResult(res);
    } finally {
      setIsParaphrasing(false);
    }
  };

  // Re-run automatically when mode or synonymLevel changes if we already have output
  useEffect(() => {
    if (result && inputText.trim()) {
      runParaphrase(inputText, mode, synonymLevel, seedOffset);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, synonymLevel]);

  const handleRephrase = () => {
    const nextSeed = seedOffset + 1;
    setSeedOffset(nextSeed);
    runParaphrase(inputText, mode, synonymLevel, nextSeed);
  };

  const handlePaste = async () => {
    try {
      const text = await navigator.clipboard.readText();
      if (text) {
        setInputText(text);
      }
    } catch {
      // Clipboard permission fallback
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const extension = file.name.toLowerCase().split('.').pop();
    try {
      if (extension === 'txt' || extension === 'md') {
        const content = await file.text();
        setInputText(content);
      } else if (extension === 'docx' || extension === 'pdf') {
        const form = new FormData();
        form.append('file', file);
        const response = await fetch('/api/v1/documents/upload', { method: 'POST', body: form });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Document extraction failed.');
        setInputText(data.text || '');
      } else {
        throw new Error('Supported formats: TXT, Markdown, DOCX and PDF.');
      }
    } catch (error) {
      window.alert(error instanceof Error ? error.message : 'Unable to read this document.');
    } finally {
      e.target.value = '';
    }
  };

  const handleCopy = async () => {
    if (!result?.plainText) return;
    await navigator.clipboard.writeText(result.plainText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    if (!result?.plainText) return;
    const blob = new Blob([result.plainText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `paraphrased-${mode.toLowerCase()}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleSwapSynonym = (tokenId: string, newWord: string) => {
    if (!result) return;
    const updatedTokens = result.tokens.map((t) => {
      if (t.id !== tokenId) return t;
      const isBackToOriginal = t.original && newWord.toLowerCase() === t.original.toLowerCase();
      return {
        ...t,
        text: newWord,
        changed: !isBackToOriginal,
      };
    });
    const plainText = updatedTokens.map((t) => t.text).join('');
    setResult({
      ...result,
      tokens: updatedTokens,
      plainText,
    });
    setActiveToken(null);
  };

  const addFrozenWord = (e: React.FormEvent) => {
    e.preventDefault();
    const w = freezeInput.trim();
    if (w && !frozenWords.includes(w.toLowerCase())) {
      setFrozenWords([...frozenWords, w.toLowerCase()]);
    }
    setFreezeInput('');
  };

  const inputWordCount = inputText.trim() ? inputText.trim().split(/\s+/).length : 0;

  const sidebarItems: { id: SidebarTool; icon: React.ReactNode; label: string }[] = [
    { id: 'Paraphraser', icon: <RefreshCw className="w-4 h-4" />, label: 'Paraphraser' },
    { id: 'AI Detector', icon: <ScanSearch className="w-4 h-4" />, label: 'AI Detector' },
    { id: 'Writing Assistant', icon: <Bot className="w-4 h-4" />, label: 'Writing Assistant' },
    { id: 'Grammar Checker', icon: <CheckCircle2 className="w-4 h-4" />, label: 'Grammar Checker' },
    { id: 'Summarizer', icon: <AlignLeft className="w-4 h-4" />, label: 'Summarizer' },
    { id: 'Plagiarism Checker', icon: <ShieldCheck className="w-4 h-4" />, label: 'Plagiarism Checker' },
    { id: 'Humanizer Flow', icon: <FileText className="w-4 h-4" />, label: 'Humanizer Flow' },
    { id: 'Citation Generator', icon: <Quote className="w-4 h-4" />, label: 'Citation Generator' },
    { id: 'Translator', icon: <Languages className="w-4 h-4" />, label: 'Translator' },
    { id: 'Editorial Review', icon: <ScanSearch className="w-4 h-4" />, label: 'Editorial Review' },
  ];

  const runAiDetector = async () => {
    if (!toolInput.trim()) return;
    setToolLoading(true);
    try {
      const r = await fetch('/api/ai-detector', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: toolInput }),
      });
      setAiResult(await r.json());
    } finally {
      setToolLoading(false);
    }
  };

  const runHumanizeLoop = async () => {
    if (!toolInput.trim()) return;
    setToolLoading(true);
    try {
      const r = await fetch('/api/humanize-loop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: toolInput }),
      });
      const data = await r.json();
      if (data.humanizedText) {
        setToolInput(data.humanizedText);
      }
      if (data.detection) {
        setAiResult(data.detection);
      }
    } finally {
      setToolLoading(false);
    }
  };

  const runWritingAssistant = async () => {
    if (!toolInput.trim()) return;
    setToolLoading(true);
    try {
      const r = await fetch('/api/writing-assistant', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: toolInput }),
      });
      setAssistantResult(await r.json());
    } finally {
      setToolLoading(false);
    }
  };

  const runGrammarCheck = async () => {
    if (!toolInput.trim()) return;
    setToolLoading(true);
    try {
      const r = await fetch('/api/grammar', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: toolInput }),
      });
      setGrammarResult(await r.json());
    } finally {
      setToolLoading(false);
    }
  };

  const runSummarize = async () => {
    if (!toolInput.trim()) return;
    setToolLoading(true);
    try {
      const r = await fetch('/api/summarize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: toolInput, length: summaryLength }),
      });
      setSummaryResult(await r.json());
    } finally {
      setToolLoading(false);
    }
  };

  const runPlagiarismCheck = async () => {
    if (!toolInput.trim() || !plagiarismSourceText.trim()) return;
    setToolLoading(true); setEditorialError(''); setPlagiarismResult(null);
    try {
      const response = await fetch('/api/v1/plagiarism/check', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: toolInput, sources: [{ name: plagiarismSourceName || 'Reference source', text: plagiarismSourceText }] }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Local originality comparison failed.');
      setPlagiarismResult(data);
    } catch (error) { setEditorialError(error instanceof Error ? error.message : 'Originality check failed.'); }
    finally { setToolLoading(false); }
  };

  const generateCitation = () => {
    const author = citationAuthor.trim() || '[Author]';
    const title = citationTitle.trim() || '[Title]';
    const year = citationYear.trim() || 'n.d.';
    const publisher = citationPublisher.trim();
    const url = citationUrl.trim();
    let output = '';
    if (citationStyle === 'APA 7') {
      output = author + ' (' + year + '). ' + title + '.' + (publisher ? ' ' + publisher + '.' : '') + (url ? ' ' + url : '');
    } else if (citationStyle === 'MLA 9') {
      output = author + '. "' + title + '."' + (publisher ? ' ' + publisher + ',' : '') + ' ' + year + '.' + (url ? ' ' + url + '.' : '');
    } else {
      // Harvard author-date reference. The exact punctuation can vary by institution and source type.
      output = author + ' (' + year + ') ' + title + '.' + (publisher ? ' ' + publisher + '.' : '') + (url ? ' Available at: ' + url + ' (Accessed: ' + new Date().toLocaleDateString('en-GB') + ').' : '');
    }
    setCitationResult(output);
  };
  const runTranslation = async () => {
    if (!toolInput.trim() || !targetLanguage.trim()) return;
    setToolLoading(true); setEditorialError(''); setTranslationResult('');
    try {
      const response = await fetch('/api/v1/tools/translate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: toolInput, target_language: targetLanguage }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Translation failed. Check the local writing model.');
      setTranslationResult(data.text || '');
    } catch (error) { setEditorialError(error instanceof Error ? error.message : 'Translation failed.'); }
    finally { setToolLoading(false); }
  };

  const runEditorialScan = async () => {
    if (!toolInput.trim()) return;
    setToolLoading(true); setEditorialError(''); setSentenceRevisions({});
    try {
      const options = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: toolInput }) };
      const responses = await Promise.all([fetch('/api/v1/tools/academic-scan', options), fetch('/api/v1/tools/scan-writing-patterns', options)]);
      const academic = await responses[0].json(); const patterns = await responses[1].json();
      if (!responses[0].ok) throw new Error(academic.detail || 'Academic scan failed.');
      if (!responses[1].ok) throw new Error(patterns.detail || 'Sentence scan failed.');
      setAcademicScan(academic); setPatternItems(patterns.items || []);
    } catch (error) { setEditorialError(error instanceof Error ? error.message : 'Editorial scan failed.'); }
    finally { setToolLoading(false); }
  };

  const rewriteFlaggedSentence = async (item: { id: string; text: string }) => {
    setEditorialBusy(item.id); setEditorialError('');
    try {
      const response = await fetch('/api/v1/tools/refine', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: item.text, task: editorialMode }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Rewrite failed. Check the local writing model.');
      setSentenceRevisions((current) => ({ ...current, [item.id]: data.text || '' }));
    } catch (error) { setEditorialError(error instanceof Error ? error.message : 'Sentence rewrite failed.'); }
    finally { setEditorialBusy(null); }
  };

  const applySentenceRevision = (item: { id: string; text: string }) => {
    const revised = sentenceRevisions[item.id]; if (!revised) return;
    const index = toolInput.indexOf(item.text);
    if (index < 0) { setEditorialError('The source sentence changed. Run the scan again.'); return; }
    setToolInput(toolInput.slice(0, index) + revised + toolInput.slice(index + item.text.length));
    setSentenceRevisions({}); setAcademicScan(null); setPatternItems([]);
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8F9FA] text-[#222222]">
      {/* Top Navbar */}
      <header className="h-14 bg-[#0F3C65] border-b border-[#0B2E4E] px-4 lg:px-6 flex items-center justify-between sticky top-0 z-30 text-white">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 cursor-pointer" onClick={() => setActiveTool('Paraphraser')}>
            <div className="w-8 h-8 rounded-lg bg-[#FFF2BA] flex items-center justify-center text-[#0F3C65] shadow-sm">
              <Wand2 className="w-4 h-4" />
            </div>
            <span className="font-bold text-lg tracking-tight text-white">
              Humanizer<span className="text-[#FFF2BA]">AI</span>
            </span>
          </div>
          <span className="hidden sm:inline-block text-xs font-semibold text-[#0F3C65] bg-[#FFF2BA] px-2.5 py-0.5 rounded-full">
            Paraphrasing &amp; Detection
          </span>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={() => {
              loadDataset();
              setShowModelModal(true);
            }}
            title="Click to view Ollama & Local Dataset Training"
            className="flex items-center gap-1.5 text-[11px] font-semibold px-3 py-1.5 rounded-full border border-[#FFF2BA]/40 bg-[#FFF2BA] text-[#0F3C65] hover:bg-[#F3E299] transition cursor-pointer"
          >
            <span className={`w-2 h-2 rounded-full ${ollamaStatus.connected ? 'bg-emerald-600' : 'bg-[#0F3C65]'}`} />
            {ollamaStatus.connected ? `Ollama: ${ollamaStatus.activeModel}` : 'Local ML & Dataset'}
          </button>
          <button
            onClick={() => setShowCompareModal(true)}
            className="hidden md:flex items-center gap-1.5 text-xs font-semibold text-[#FFF2BA] hover:text-white px-2.5 py-1.5 rounded-md hover:bg-white/10 transition cursor-pointer"
          >
            <Columns2 className="w-3.5 h-3.5" />
            Compare Modes
          </button>
          <button
            title="Settings"
            className="p-2 text-[#FFF2BA] hover:text-white hover:bg-white/10 rounded-full transition cursor-pointer"
          >
            <Settings className="w-4 h-4" />
          </button>
          <button
            title="Account"
            className="w-8 h-8 rounded-full bg-[#FFF2BA] text-[#0F3C65] flex items-center justify-center font-semibold text-xs cursor-pointer"
          >
            <User className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Main Layout */}
      <div className="flex flex-1 overflow-hidden">
        {/* Left Sidebar */}
        <aside className="hidden md:flex flex-col w-52 bg-white border-r border-[#E5E7EB] py-4 px-2.5 shrink-0">
          <nav className="space-y-1">
            {sidebarItems.map((item) => {
              const isActive = activeTool === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTool(item.id)}
                  className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition cursor-pointer ${
                    isActive
                      ? 'bg-[#FFF2BA] text-[#0F3C65] font-semibold'
                      : 'text-[#4B5563] hover:bg-[#F3F4F6] hover:text-[#111827]'
                  }`}
                >
                  <span className={isActive ? 'text-[#0F3C65]' : 'text-[#6B7280]'}>{item.icon}</span>
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="mt-auto pt-4 px-2">
            <div className="bg-[#F8F9FA] border border-[#E5E7EB] rounded-xl p-3 text-xs text-[#4B5563]">
              <div className="font-semibold text-[#111827] mb-1 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-[#0F3C65]" />
                Free Plan Active
              </div>
              <p className="text-[11px] leading-relaxed text-[#6B7280]">
                All 10 paraphrasing modes & interactive synonyms enabled.
              </p>
            </div>
          </div>
        </aside>

        {/* Main Workspace */}
        <main className="flex-1 overflow-y-auto p-3 sm:p-5 lg:p-6">
          {activeTool === 'AI Detector' ? (
            <div className="max-w-6xl mx-auto">
              <div className="bg-white border border-[#E0E4E8] rounded-2xl shadow-sm overflow-hidden grid grid-cols-1 lg:grid-cols-12 min-h-[520px]">
                {/* Left Editor Pane */}
                <div className="lg:col-span-7 flex flex-col p-5 border-b lg:border-b-0 lg:border-r border-[#E5E7EB] relative">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs font-semibold text-[#6B7280]">
                      {toolInput.trim() ? toolInput.trim().split(/\s+/).length : 0} words
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        onClick={async () => {
                          try {
                            const t = await navigator.clipboard.readText();
                            if (t) setToolInput(t);
                          } catch {}
                        }}
                        className="flex items-center gap-1.5 bg-[#0F3C65] hover:bg-[#0B2E4E] text-white text-xs font-semibold px-3 py-1.5 rounded-full transition cursor-pointer"
                      >
                        <ClipboardPaste className="w-3.5 h-3.5" />
                        Paste
                      </button>
                      <button
                        onClick={() =>
                          setToolInput(
                            'Furthermore, modern technology plays a crucial role in contemporary society. It is important to note that individuals utilize digital platforms to maximize productivity. Consequently, organizations must adapt to these comprehensive changes in order to remain competitive.'
                          )
                        }
                        className="text-xs font-semibold text-[#0F3C65] hover:bg-[#FFF2BA] px-3 py-1.5 rounded-full border border-[#F3E299] transition cursor-pointer"
                      >
                        Try Sample
                      </button>
                    </div>
                  </div>

                  <textarea
                    value={toolInput}
                    onChange={(e) => setToolInput(e.target.value)}
                    placeholder="Add at least 40 words to detect AI content..."
                    className="w-full flex-1 min-h-[300px] resize-none border-0 focus:outline-none text-[15px] leading-relaxed text-[#1F2937] placeholder:text-[#9CA3AF]"
                  />

                  {/* Bottom Floating Action Pill: Rewrite | Detect AI */}
                  <div className="pt-4 flex items-center justify-center relative">
                    {showRewriteMenu && (
                      <div className="absolute bottom-14 z-30 w-72 bg-white border border-[#E5E7EB] rounded-2xl shadow-xl p-2 text-left">
                        <button
                          onClick={() => {
                            setShowRewriteMenu(false);
                            runHumanizeLoop();
                          }}
                          className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium text-[#1F2937] hover:bg-[#FFF2BA] hover:text-[#0F3C65] transition cursor-pointer"
                        >
                          <RefreshCw className="w-4 h-4 text-[#0F3C65]" />
                          <span>Standard</span>
                        </button>
                        <button
                          onClick={() => {
                            setShowRewriteMenu(false);
                            runHumanizeLoop();
                          }}
                          className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium text-[#1F2937] hover:bg-[#FFF2BA] hover:text-[#0F3C65] transition cursor-pointer"
                        >
                          <Bot className="w-4 h-4 text-[#0F3C65]" />
                          <span>Humanize</span>
                        </button>
                        <button
                          onClick={() => {
                            setShowRewriteMenu(false);
                            setInputText(toolInput);
                            setMode('Formal');
                            setActiveTool('Paraphraser');
                            runParaphrase(toolInput, 'Formal', synonymLevel, seedOffset);
                          }}
                          className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium text-[#1F2937] hover:bg-[#FFF2BA] hover:text-[#0F3C65] transition cursor-pointer"
                        >
                          <Briefcase className="w-4 h-4 text-[#0F3C65]" />
                          <span>Formally</span>
                        </button>
                        <button
                          onClick={() => {
                            setShowRewriteMenu(false);
                            setInputText(toolInput);
                            setMode('Academic');
                            setActiveTool('Paraphraser');
                            runParaphrase(toolInput, 'Academic', synonymLevel, seedOffset);
                          }}
                          className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium text-[#1F2937] hover:bg-[#FFF2BA] hover:text-[#0F3C65] transition cursor-pointer"
                        >
                          <GraduationCap className="w-4 h-4 text-[#0F3C65]" />
                          <span>Academically</span>
                        </button>
                        <button
                          onClick={() => setShowMoreModes(!showMoreModes)}
                          className="w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-sm font-medium text-[#1F2937] hover:bg-[#F3F4F6] transition cursor-pointer"
                        >
                          <span className="flex items-center gap-3">
                            <MoreHorizontal className="w-4 h-4 text-[#6B7280]" />
                            <span>More</span>
                          </span>
                          <ChevronRight className={`w-4 h-4 text-[#6B7280] transition ${showMoreModes ? 'rotate-90' : ''}`} />
                        </button>
                        {showMoreModes && (
                          <div className="pl-9 pr-2 pb-1 space-y-1">
                            {(['Fluency', 'Simple', 'Creative', 'Expand', 'Shorten'] as ParaphraseMode[]).map((m) => (
                              <button
                                key={m}
                                onClick={() => {
                                  setShowRewriteMenu(false);
                                  setInputText(toolInput);
                                  setMode(m);
                                  setActiveTool('Paraphraser');
                                  runParaphrase(toolInput, m, synonymLevel, seedOffset);
                                }}
                                className="w-full text-left px-2.5 py-1.5 rounded-lg text-xs font-medium text-[#4B5563] hover:bg-[#FFF2BA] hover:text-[#0F3C65] cursor-pointer"
                              >
                                {m}
                              </button>
                            ))}
                          </div>
                        )}
                        <div className="my-1.5 border-t border-[#E5E7EB]" />
                        <button
                          onClick={() => {
                            setShowRewriteMenu(false);
                            setInputText(toolInput);
                            setMode('Custom');
                            setActiveTool('Paraphraser');
                            runParaphrase(toolInput, 'Custom', synonymLevel, seedOffset);
                          }}
                          className="w-full flex items-start gap-3 px-3 py-2.5 rounded-xl text-left hover:bg-[#FFF2BA] transition cursor-pointer"
                        >
                          <Zap className="w-4 h-4 text-[#0F3C65] mt-0.5 shrink-0" />
                          <div>
                            <div className="text-sm font-semibold text-[#1F2937]">Custom</div>
                            <div className="text-[11px] text-[#6B7280] leading-snug">
                              Provide your own instructions for stylised, specific rewrites
                            </div>
                          </div>
                        </button>
                      </div>
                    )}

                    <div className="inline-flex items-center bg-[#F3F4F6] border border-[#E5E7EB] rounded-full p-1 shadow-xs">
                      <button
                        onClick={() => setShowRewriteMenu(!showRewriteMenu)}
                        disabled={!toolInput.trim() || toolLoading}
                        className="flex items-center gap-1.5 px-4 py-1.5 rounded-full text-xs font-semibold text-[#4B5563] hover:text-[#111827] hover:bg-white disabled:opacity-40 transition cursor-pointer"
                      >
                        <RefreshCw className={`w-3.5 h-3.5 ${toolLoading ? 'animate-spin' : ''}`} />
                        Rewrite
                      </button>
                      <button
                        onClick={runAiDetector}
                        disabled={!toolInput.trim() || toolLoading}
                        className="flex items-center gap-1.5 px-4 py-1.5 rounded-full text-xs font-semibold bg-[#0F3C65] text-white hover:bg-[#0B2E4E] disabled:opacity-50 shadow-xs transition cursor-pointer"
                      >
                        <ScanSearch className="w-3.5 h-3.5" />
                        {toolLoading ? 'Detecting...' : 'Detect AI'}
                      </button>
                    </div>
                  </div>
                </div>

                {/* Right Analysis Pane */}
                <div className="lg:col-span-5 bg-[#FAFAFA] p-5 flex flex-col gap-4">
                  {/* Writing Assistant Mini Card */}
                  <div
                    onClick={() => setActiveTool('Writing Assistant')}
                    className="bg-white border border-[#E5E7EB] rounded-xl p-3.5 flex items-center justify-between cursor-pointer hover:border-[#0F3C65] transition"
                  >
                    <div className="flex items-center gap-2.5">
                      <div className="w-7 h-7 rounded-lg bg-[#FFF2BA] text-[#0F3C65] flex items-center justify-center">
                        <Bot className="w-4 h-4" />
                      </div>
                      <span className="text-sm font-semibold text-[#111827]">Writing assistant</span>
                    </div>
                    <span className="text-xs text-[#0F3C65] font-medium">Open →</span>
                  </div>

                  {/* Detect AI Card */}
                  <div className="bg-white border border-[#E5E7EB] rounded-xl p-4 flex-1 flex flex-col justify-between space-y-4">
                    <div>
                      <div className="flex items-center gap-2 mb-4">
                        <div className="w-7 h-7 rounded-lg bg-[#FEF2F2] text-[#D9534F] flex items-center justify-center">
                          <ScanSearch className="w-4 h-4" />
                        </div>
                        <span className="text-sm font-bold text-[#111827]">Detect AI</span>
                      </div>

                      <div className="border border-[#E5E7EB] rounded-xl p-4 bg-[#FCFCFD] flex items-center justify-between gap-4">
                        <div>
                          <div className="text-3xl font-bold text-[#111827]">
                            {aiResult ? `${aiResult.aiScore}%` : '--%'}
                          </div>
                          <div className="text-xs text-[#6B7280] mt-0.5">of text is likely AI</div>
                        </div>

                        <div className="space-y-2 text-xs flex-1 max-w-[180px]">
                          <div className="flex items-center justify-between">
                            <span className="flex items-center gap-1.5 text-[#374151]">
                              <span className="w-2.5 h-2.5 rounded-full bg-[#F59E0B]" />
                              AI-generated
                            </span>
                            <span className="font-semibold text-[#111827]">
                              {aiResult ? `${aiResult.aiGeneratedScore ?? aiResult.aiScore}%` : '--%'}
                            </span>
                          </div>
                          <div className="flex items-center justify-between">
                            <span className="flex items-center gap-1.5 text-[#374151]">
                              <span className="w-2.5 h-2.5 rounded-full bg-[#3B82F6]" />
                              AI-refined
                            </span>
                            <span className="font-semibold text-[#111827]">
                              {aiResult ? `${aiResult.aiRefinedScore ?? 0}%` : '--%'}
                            </span>
                          </div>
                          <div className="flex items-center justify-between">
                            <span className="flex items-center gap-1.5 text-[#374151]">
                              <span className="w-2.5 h-2.5 rounded-full bg-[#0F3C65]" />
                              Human-written
                            </span>
                            <span className="font-semibold text-[#111827]">
                              {aiResult ? `${aiResult.humanScore}%` : '--%'}
                            </span>
                          </div>
                        </div>
                      </div>

                      {aiResult && (
                        <div className="mt-4 space-y-3 max-h-60 overflow-y-auto pr-1">
                          {aiResult.triggers && aiResult.triggers.length > 0 && (
                            <div className="p-2.5 rounded-lg bg-[#FFF2BA]/60 border border-[#F3E299]">
                              <div className="text-[11px] font-bold text-[#0F3C65] mb-1">
                                AI Detector Trigger Analysis
                              </div>
                              <ul className="space-y-0.5 text-[11px] text-[#374151]">
                                {aiResult.triggers.map((t, i) => (
                                  <li key={i}>• {t}</li>
                                ))}
                              </ul>
                            </div>
                          )}

                          {aiResult.flaggedPhrases && aiResult.flaggedPhrases.length > 0 && (
                            <div className="p-2.5 rounded-lg bg-[#FEF2F2] border border-[#FECACA]">
                              <div className="text-[11px] font-bold text-[#991B1B] mb-1.5">
                                AI-Like Phrases Flagged
                              </div>
                              <div className="flex flex-wrap gap-1">
                                {aiResult.flaggedPhrases.map((p, i) => (
                                  <span
                                    key={i}
                                    className="text-[10px] font-medium bg-white text-[#DC2626] border border-[#FECACA] px-2 py-0.5 rounded-full"
                                  >
                                    {p}
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                          {aiResult.sentences.map((s, idx) => (
                            <div
                              key={idx}
                              className={`p-2.5 rounded-lg border text-xs ${
                                s.aiProbability >= 60
                                  ? 'bg-[#FEF2F2] border-[#FECACA]'
                                  : s.aiProbability >= 40
                                    ? 'bg-[#FFFBEB] border-[#FDE68A]'
                                    : 'bg-[#F8F9FA] border-[#E5E7EB]'
                              }`}
                            >
                              <p className="text-[#1F2937]">{s.text}</p>
                              <div className="mt-1 flex items-center justify-between text-[11px] text-[#6B7280]">
                                <span>{s.reason}</span>
                                <span className="font-semibold">{s.aiProbability}% AI</span>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    <div className="bg-[#F8F9FA] border border-[#E5E7EB] rounded-xl p-3 text-center space-y-2">
                      {aiResult ? (
                        <>
                          <div className="text-xs font-semibold text-[#111827]">{aiResult.verdict}</div>
                          <button
                            onClick={runHumanizeLoop}
                            disabled={toolLoading}
                            className="w-full bg-[#0F3C65] hover:bg-[#0B2E4E] disabled:opacity-50 text-white text-xs font-semibold py-2 rounded-full transition cursor-pointer"
                          >
                            {toolLoading ? 'Rewriting & Retesting...' : 'Rewrite to Humanize'}
                          </button>
                        </>
                      ) : (
                        <>
                          <div className="text-xs font-semibold text-[#111827]">
                            Add at least 40 words to begin analysis
                          </div>
                          <p className="text-[11px] text-[#6B7280]">
                            Never rely on AI detection alone to make decisions that could impact someone&apos;s career or academic standing.
                          </p>
                        </>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : activeTool === 'Writing Assistant' ? (
            <div className="max-w-5xl mx-auto space-y-4">
              <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm">
                <h2 className="font-bold text-lg text-[#111827] flex items-center gap-2 mb-3">
                  <Bot className="w-5 h-5 text-[#0F3C65]" />
                  AI Writing Assistant
                </h2>
                <textarea
                  value={toolInput}
                  onChange={(e) => setToolInput(e.target.value)}
                  placeholder="Enter your draft to get tone, clarity, and readability feedback..."
                  className="w-full min-h-[180px] border border-[#E5E7EB] rounded-xl p-3 text-sm focus:outline-none focus:border-[#0F3C65]"
                />
                <div className="mt-3 flex justify-end">
                  <button
                    onClick={runWritingAssistant}
                    disabled={!toolInput.trim() || toolLoading}
                    className="bg-[#0F3C65] hover:bg-[#0B2E4E] disabled:opacity-50 text-white text-sm font-semibold px-6 py-2 rounded-full transition cursor-pointer"
                  >
                    {toolLoading ? 'Analyzing...' : 'Analyze Writing'}
                  </button>
                </div>
              </div>
              {assistantResult && (
                <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-4">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    <div className="p-3 rounded-xl bg-[#F8F9FA] border border-[#E5E7EB]">
                      <div className="text-xs text-[#6B7280]">Clarity Score</div>
                      <div className="text-xl font-bold text-[#0F3C65]">{assistantResult.clarityScore}/100</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#F8F9FA] border border-[#E5E7EB]">
                      <div className="text-xs text-[#6B7280]">Detected Tone</div>
                      <div className="text-sm font-bold text-[#111827] mt-1">{assistantResult.tone}</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#F8F9FA] border border-[#E5E7EB]">
                      <div className="text-xs text-[#6B7280]">Word Count</div>
                      <div className="text-xl font-bold text-[#111827]">{assistantResult.wordCount}</div>
                    </div>
                    <div className="p-3 rounded-xl bg-[#F8F9FA] border border-[#E5E7EB]">
                      <div className="text-xs text-[#6B7280]">Reading Time</div>
                      <div className="text-xl font-bold text-[#111827]">{assistantResult.readingTimeSec}s</div>
                    </div>
                  </div>
                  <div>
                    <div className="text-xs font-semibold text-[#6B7280] mb-2">Suggestions</div>
                    <ul className="space-y-1.5">
                      {assistantResult.suggestions.map((s, i) => (
                        <li key={i} className="text-sm text-[#374151] bg-[#FFF2BA] px-3 py-2 rounded-lg">
                          • {s}
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}
            </div>
          ) : activeTool === 'Grammar Checker' ? (
            <div className="max-w-5xl mx-auto space-y-4">
              <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm">
                <h2 className="font-bold text-lg text-[#111827] flex items-center gap-2 mb-3">
                  <CheckCircle2 className="w-5 h-5 text-[#0F3C65]" />
                  Grammar Checker
                </h2>
                <textarea
                  value={toolInput}
                  onChange={(e) => setToolInput(e.target.value)}
                  placeholder="Paste text to check for grammar, spelling, and spacing issues..."
                  className="w-full min-h-[180px] border border-[#E5E7EB] rounded-xl p-3 text-sm focus:outline-none focus:border-[#0F3C65]"
                />
                <div className="mt-3 flex justify-end">
                  <button
                    onClick={runGrammarCheck}
                    disabled={!toolInput.trim() || toolLoading}
                    className="bg-[#0F3C65] hover:bg-[#0B2E4E] disabled:opacity-50 text-white text-sm font-semibold px-6 py-2 rounded-full transition cursor-pointer"
                  >
                    {toolLoading ? 'Checking...' : 'Check Grammar'}
                  </button>
                </div>
              </div>
              {grammarResult && (
                <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-bold text-[#111827]">
                      {grammarResult.issueCount} {grammarResult.issueCount === 1 ? 'issue' : 'issues'} found
                    </span>
                    {grammarResult.issueCount > 0 && (
                      <button
                        onClick={() => setToolInput(grammarResult.corrected)}
                        className="text-xs font-semibold bg-[#0F3C65] text-white px-4 py-1.5 rounded-full cursor-pointer"
                      >
                        Fix All
                      </button>
                    )}
                  </div>
                  {grammarResult.issues.map((iss, i) => (
                    <div key={i} className="text-xs bg-[#FEF2F2] text-[#991B1B] px-3 py-2 rounded-lg">
                      {iss.message}
                    </div>
                  ))}
                  <div className="p-3 rounded-xl bg-[#F8F9FA] border border-[#E5E7EB] text-sm text-[#1F2937]">
                    {grammarResult.corrected}
                  </div>
                </div>
              )}
            </div>
          ) : activeTool === 'Summarizer' ? (
            <div className="max-w-5xl mx-auto space-y-4">
              <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm">
                <div className="flex items-center justify-between mb-3 flex-wrap gap-2">
                  <h2 className="font-bold text-lg text-[#111827] flex items-center gap-2">
                    <AlignLeft className="w-5 h-5 text-[#0F3C65]" />
                    Summarizer
                  </h2>
                  <div className="flex items-center gap-1 bg-[#F3F4F6] p-1 rounded-full">
                    {(['short', 'medium', 'detailed'] as const).map((len) => (
                      <button
                        key={len}
                        onClick={() => setSummaryLength(len)}
                        className={`px-3 py-1 rounded-full text-xs font-semibold capitalize cursor-pointer ${
                          summaryLength === len ? 'bg-white text-[#0F3C65] shadow-xs' : 'text-[#6B7280]'
                        }`}
                      >
                        {len}
                      </button>
                    ))}
                  </div>
                </div>
                <textarea
                  value={toolInput}
                  onChange={(e) => setToolInput(e.target.value)}
                  placeholder="Paste an article or long text to summarize..."
                  className="w-full min-h-[180px] border border-[#E5E7EB] rounded-xl p-3 text-sm focus:outline-none focus:border-[#0F3C65]"
                />
                <div className="mt-3 flex justify-end">
                  <button
                    onClick={runSummarize}
                    disabled={!toolInput.trim() || toolLoading}
                    className="bg-[#0F3C65] hover:bg-[#0B2E4E] disabled:opacity-50 text-white text-sm font-semibold px-6 py-2 rounded-full transition cursor-pointer"
                  >
                    {toolLoading ? 'Summarizing...' : 'Summarize'}
                  </button>
                </div>
              </div>
              {summaryResult && (
                <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-3">
                  <div className="text-xs font-semibold text-[#6B7280]">Summary</div>
                  <p className="text-sm leading-relaxed text-[#1F2937]">{summaryResult.summary}</p>
                </div>
              )}
            </div>
          ) : activeTool === 'Plagiarism Checker' ? (
            <div className="max-w-5xl mx-auto space-y-4">
              <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-3">
                <h2 className="font-bold text-lg">Local Originality Checker</h2>
                <p className="text-xs text-[#6B7280]">Compare your draft with reference material you provide. This does not search the internet or a commercial plagiarism database.</p>
                <label className="block text-xs font-semibold">Your document</label>
                <textarea value={toolInput} onChange={(e) => setToolInput(e.target.value)} placeholder="Paste the text to check..." className="w-full min-h-[170px] border border-[#E5E7EB] rounded-xl p-3 text-sm" />
                <label className="block text-xs font-semibold">Reference source name</label>
                <input value={plagiarismSourceName} onChange={(e) => setPlagiarismSourceName(e.target.value)} className="w-full border border-[#E5E7EB] rounded-lg px-3 py-2 text-sm" />
                <label className="block text-xs font-semibold">Reference source text</label>
                <textarea value={plagiarismSourceText} onChange={(e) => setPlagiarismSourceText(e.target.value)} placeholder="Paste the source text to compare against..." className="w-full min-h-[150px] border border-[#E5E7EB] rounded-xl p-3 text-sm" />
                <div className="flex justify-end"><button onClick={runPlagiarismCheck} disabled={!toolInput.trim() || !plagiarismSourceText.trim() || toolLoading} className="bg-[#0F3C65] text-white text-sm font-semibold px-6 py-2 rounded-full disabled:opacity-50">{toolLoading ? 'Comparing...' : 'Check supplied sources'}</button></div>
              </div>
              {plagiarismResult && <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 space-y-3"><div className="grid grid-cols-2 sm:grid-cols-4 gap-2">{[['Similarity', plagiarismResult.overall_similarity + '%'], ['Level', plagiarismResult.level], ['Matched words', plagiarismResult.longest_match_words], ['Sources', plagiarismResult.sources_checked]].map(([label, value]) => <div key={label} className="bg-[#F8F9FA] rounded-lg p-3"><div className="text-xs text-[#6B7280]">{label}</div><div className="font-bold text-lg">{value}</div></div>)}</div>{plagiarismResult.matches?.map((match: any, index: number) => <div key={index} className="border border-[#E5E7EB] rounded-lg p-3"><div className="text-sm font-semibold">{match.source} · {match.similarity}% overlap</div><p className="text-xs text-[#6B7280] mt-1">{match.excerpt_text}</p></div>)}<p className="text-xs text-[#6B7280]">{plagiarismResult.scope}</p></div>}
              {editorialError && <p role="alert" className="text-sm text-red-700">{editorialError}</p>}
            </div>
          ) : activeTool === 'Citation Generator' ? (
            <div className="max-w-3xl mx-auto bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-3">
              <h2 className="font-bold text-lg">Citation Formatter</h2><p className="text-xs text-[#6B7280]">Create a basic reference entry from details you supply. Verify punctuation and source metadata against your institution's referencing guide.</p>
              <label className="block text-xs font-semibold">Style</label><select value={citationStyle} onChange={(e) => { setCitationStyle(e.target.value); setCitationResult(''); }} className="border border-[#E5E7EB] rounded-lg px-3 py-2 text-sm"><option>APA 7</option><option>MLA 9</option><option>Harvard</option></select>
              <label className="block text-xs font-semibold">Author or organisation</label><input value={citationAuthor} onChange={(e) => setCitationAuthor(e.target.value)} className="w-full border border-[#E5E7EB] rounded-lg px-3 py-2 text-sm" placeholder="e.g. Smith, J. or World Health Organization" />
              <label className="block text-xs font-semibold">Title</label><input value={citationTitle} onChange={(e) => setCitationTitle(e.target.value)} className="w-full border border-[#E5E7EB] rounded-lg px-3 py-2 text-sm" />
              <label className="block text-xs font-semibold">Year</label><input value={citationYear} onChange={(e) => setCitationYear(e.target.value)} className="w-full border border-[#E5E7EB] rounded-lg px-3 py-2 text-sm" />
              <label className="block text-xs font-semibold">Publisher / Journal</label><input value={citationPublisher} onChange={(e) => setCitationPublisher(e.target.value)} className="w-full border border-[#E5E7EB] rounded-lg px-3 py-2 text-sm" />
              <label className="block text-xs font-semibold">URL or DOI</label><input value={citationUrl} onChange={(e) => setCitationUrl(e.target.value)} className="w-full border border-[#E5E7EB] rounded-lg px-3 py-2 text-sm" />
              <button onClick={generateCitation} disabled={!citationTitle.trim()} className="bg-[#0F3C65] text-white text-sm font-semibold px-6 py-2 rounded-full disabled:opacity-50">Generate reference</button>
              {citationResult && <div className="bg-[#F8F9FA] border border-[#E5E7EB] rounded-lg p-4 text-sm"><p>{citationResult}</p><button onClick={() => navigator.clipboard.writeText(citationResult)} className="mt-2 text-xs font-semibold text-[#0F3C65]">Copy citation</button></div>}
            </div>
          ) : activeTool === 'Translator' ? (
            <div className="max-w-5xl mx-auto space-y-4">
              <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm">
                <h2 className="font-bold text-lg text-[#111827] flex items-center gap-2 mb-3"><Languages className="w-5 h-5" /> Translator</h2>
                <label className="block text-xs font-semibold text-[#4B5563] mb-2">Target language</label>
                <input value={targetLanguage} onChange={(e) => setTargetLanguage(e.target.value)} placeholder="French, Twi, Spanish..." className="w-full sm:w-80 border border-[#E5E7EB] rounded-lg px-3 py-2 text-sm mb-3" />
                <textarea value={toolInput} onChange={(e) => setToolInput(e.target.value)} placeholder="Paste text to translate..." className="w-full min-h-[220px] border border-[#E5E7EB] rounded-xl p-3 text-sm" />
                <div className="flex justify-end mt-3"><button onClick={runTranslation} disabled={!toolInput.trim() || !targetLanguage.trim() || toolLoading} className="bg-[#0F3C65] text-white text-sm font-semibold px-6 py-2 rounded-full disabled:opacity-50">{toolLoading ? 'Translating...' : 'Translate'}</button></div>
              </div>
              {translationResult && <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5"><div className="flex justify-between mb-2"><h3 className="font-semibold text-sm">Translation</h3><button onClick={() => navigator.clipboard.writeText(translationResult)} className="text-xs font-semibold text-[#0F3C65]">Copy</button></div><p className="text-sm leading-relaxed whitespace-pre-wrap">{translationResult}</p></div>}
              {editorialError && <p role="alert" className="text-sm text-red-700">{editorialError}</p>}
            </div>
          ) : activeTool === 'Editorial Review' ? (
            <div className="max-w-6xl mx-auto space-y-4">
              <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm">
                <h2 className="font-bold text-lg text-[#111827] mb-1">Academic & Editorial Review</h2>
                <p className="text-xs text-[#6B7280] mb-3">Scan the full draft, review specific sentences and approve individual revisions.</p>
                <div className="flex flex-wrap items-center gap-2 mb-3"><label htmlFor="editorial-style" className="text-xs font-semibold">Rewrite style</label><select id="editorial-style" value={editorialMode} onChange={(e) => setEditorialMode(e.target.value)} className="border border-[#E5E7EB] rounded-lg px-2 py-1.5 text-xs"><option value="clarity">Clarity</option><option value="academic">Academic</option><option value="concise">Concise</option><option value="natural">Natural</option><option value="formal">Formal</option><option value="simple">Plain language</option></select></div>
                <textarea value={toolInput} onChange={(e) => { setToolInput(e.target.value); setAcademicScan(null); setPatternItems([]); }} placeholder="Paste your complete academic or professional draft..." className="w-full min-h-[240px] border border-[#E5E7EB] rounded-xl p-3 text-sm leading-relaxed" />
                <div className="flex flex-wrap justify-between items-center gap-2 mt-3"><span className="text-xs text-[#6B7280]">{toolInput.trim() ? toolInput.trim().split(/\s+/).length : 0} words · evidence and citation review</span><button onClick={runEditorialScan} disabled={!toolInput.trim() || toolLoading} className="bg-[#0F3C65] text-white text-sm font-semibold px-6 py-2 rounded-full disabled:opacity-50">{toolLoading ? 'Scanning...' : 'Scan entire document'}</button></div>
              </div>
              {editorialError && <p role="alert" className="bg-red-50 text-red-700 text-sm rounded-lg p-3">{editorialError}</p>}
              {academicScan && <section className="bg-white border border-[#E0E4E8] rounded-2xl p-5 space-y-3"><h3 className="font-bold">Document overview</h3><div className="grid grid-cols-2 sm:grid-cols-5 gap-2">{Object.entries(academicScan.metrics || {}).map(([key, value]) => <div key={key} className="bg-[#F8F9FA] border border-[#E5E7EB] rounded-lg p-3"><div className="text-[11px] text-[#6B7280] capitalize">{key.replace(/_/g, ' ')}</div><div className="text-lg font-bold text-[#0F3C65]">{String(value)}</div></div>)}</div><h3 className="font-bold">Academic checks ({academicScan.findings?.length || 0})</h3>{academicScan.findings?.map((finding: any) => <div key={finding.id} className="border border-[#E5E7EB] rounded-lg p-3"><div className="text-sm font-semibold">{finding.title} <span className="text-[10px] text-[#0F3C65]">{finding.severity}</span></div><p className="text-xs text-[#4B5563] mt-1">{finding.message}</p>{finding.evidence?.map((entry: string, index: number) => <p key={index} className="text-xs text-[#6B7280] mt-1">• {entry}</p>)}</div>)}<p className="text-[11px] text-[#6B7280]">Editorial assistance only. This scan does not establish authorship or verify source authenticity.</p></section>}
              {patternItems.length > 0 && <section className="bg-white border border-[#E0E4E8] rounded-2xl p-5 space-y-3"><div className="flex justify-between"><h3 className="font-bold">Sentence-level review</h3><span className="text-xs text-[#6B7280]">{patternItems.length} passages flagged for review</span></div>{patternItems.map((item) => <div key={item.id} className="border border-[#E5E7EB] rounded-xl p-3 space-y-2"><div className="flex justify-between items-center gap-2"><span className="text-xs font-semibold text-[#0F3C65]">{item.severity} · {item.word_count} words</span><button onClick={() => rewriteFlaggedSentence(item)} disabled={editorialBusy !== null} className="text-xs font-semibold px-3 py-1.5 rounded-full bg-[#0F3C65] text-white disabled:opacity-50">{editorialBusy === item.id ? 'Rewriting...' : 'Rewrite sentence'}</button></div><p className="text-sm leading-relaxed">{item.text}</p><p className="text-xs text-[#6B7280]">{item.reasons.join(' · ')}</p>{sentenceRevisions[item.id] && <div className="grid md:grid-cols-2 gap-2"><div className="bg-[#F8F9FA] rounded-lg p-3"><div className="text-[11px] font-semibold mb-1">Original</div><p className="text-sm">{item.text}</p></div><div className="bg-[#F0F9FA] rounded-lg p-3"><div className="text-[11px] font-semibold mb-1">Suggested revision</div><p className="text-sm">{sentenceRevisions[item.id]}</p><button onClick={() => applySentenceRevision(item)} className="mt-2 text-xs font-semibold bg-[#0F3C65] text-white px-3 py-1.5 rounded-full">Apply revision</button></div></div>}</div>)}</section>}
            </div>
          ) : activeTool !== 'Paraphraser' ? (
            <div className="max-w-3xl mx-auto mt-10 bg-white border border-[#E5E7EB] rounded-2xl p-8 text-center shadow-sm">
              <div className="w-12 h-12 rounded-full bg-[#FFF2BA] text-[#0F3C65] flex items-center justify-center mx-auto mb-4">
                <Sparkles className="w-6 h-6" />
              </div>
              <h2 className="text-xl font-bold text-[#111827] mb-2">{activeTool}</h2>
              <p className="text-sm text-[#6B7280] mb-6 max-w-md mx-auto">
                Switch to Paraphraser, AI Detector, Writing Assistant, Grammar Checker, or Summarizer to use the live tools.
              </p>
              <button
                onClick={() => setActiveTool('Paraphraser')}
                className="bg-[#0F3C65] hover:bg-[#0B2E4E] text-white text-sm font-semibold px-5 py-2.5 rounded-full transition cursor-pointer"
              >
                Open Paraphraser
              </button>
            </div>
          ) : (
            <div className="max-w-6xl mx-auto space-y-3">
              {/* Language Selector Bar */}
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div className="flex items-center gap-1 overflow-x-auto pb-1">
                  {LANGUAGES.map((lang) => (
                    <button
                      key={lang}
                      onClick={() => setLanguage(lang)}
                      className={`px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap transition cursor-pointer ${
                        language === lang
                          ? 'bg-[#FFF2BA] text-[#0F3C65] font-semibold'
                          : 'text-[#6B7280] hover:text-[#111827] hover:bg-white'
                      }`}
                    >
                      {lang}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-2">
                  <button
                    onClick={() => setShowFreezeBar(!showFreezeBar)}
                    className={`flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-full border transition cursor-pointer ${
                      showFreezeBar || frozenWords.length > 0
                        ? 'bg-[#EFF6FF] border-[#BFDBFE] text-[#1D4ED8]'
                        : 'bg-white border-[#E5E7EB] text-[#4B5563] hover:bg-[#F3F4F6]'
                    }`}
                  >
                    <Snowflake className="w-3.5 h-3.5" />
                    Freeze Words {frozenWords.length > 0 && `(${frozenWords.length})`}
                  </button>
                </div>
              </div>

              {/* Freeze Words Bar */}
              {showFreezeBar && (
                <div className="bg-white border border-[#E5E7EB] rounded-xl p-3 flex flex-wrap items-center gap-2 shadow-xs">
                  <form onSubmit={addFrozenWord} className="flex items-center gap-2">
                    <input
                      type="text"
                      value={freezeInput}
                      onChange={(e) => setFreezeInput(e.target.value)}
                      placeholder="Add word to freeze..."
                      className="text-xs border border-[#D1D5DB] rounded-lg px-2.5 py-1.5 focus:outline-none focus:border-[#0F3C65]"
                    />
                    <button
                      type="submit"
                      className="text-xs font-semibold bg-[#0F3C65] text-white px-3 py-1.5 rounded-lg hover:bg-[#0B2E4E] transition cursor-pointer"
                    >
                      Freeze
                    </button>
                  </form>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {frozenWords.map((w) => (
                      <span
                        key={w}
                        className="inline-flex items-center gap-1 text-xs bg-[#EFF6FF] text-[#1D4ED8] px-2.5 py-1 rounded-full border border-[#BFDBFE]"
                      >
                        {w}
                        <button
                          onClick={() => setFrozenWords(frozenWords.filter((fw) => fw !== w))}
                          className="hover:text-[#1E3A8A] cursor-pointer"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </span>
                    ))}
                    {frozenWords.length === 0 && (
                      <span className="text-xs text-[#9CA3AF]">
                        Frozen words will not be altered when paraphrasing.
                      </span>
                    )}
                  </div>
                </div>
              )}

              {/* Main Editor Card */}
              <div className="bg-white border border-[#E0E4E8] rounded-2xl shadow-sm overflow-hidden">
                {/* Modes & Synonyms Bar */}
                <div className="border-b border-[#E5E7EB] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 bg-[#FAFAFA]">
                  <div className="flex items-center gap-1 overflow-x-auto">
                    <span className="text-xs font-semibold text-[#6B7280] mr-2 hidden sm:inline">
                      Modes:
                    </span>
                    {MODES.map((m) => {
                      const active = mode === m.id;
                      return (
                        <button
                          key={m.id}
                          onClick={() => setMode(m.id)}
                          className={`relative px-3 py-1.5 text-xs sm:text-sm font-medium whitespace-nowrap rounded-md transition cursor-pointer ${
                            active
                              ? 'text-[#0F3C65] font-semibold bg-[#FFF2BA]'
                              : 'text-[#4B5563] hover:text-[#111827] hover:bg-[#F3F4F6]'
                          }`}
                        >
                          {m.label}
                          {active && (
                            <span className="absolute bottom-0 left-2 right-2 h-0.5 bg-[#0F3C65] rounded-full" />
                          )}
                        </button>
                      );
                    })}
                  </div>

                  {/* Synonyms Slider */}
                  <div className="flex items-center gap-2.5 shrink-0 ml-auto">
                    <span className="text-xs font-medium text-[#4B5563]">Synonyms:</span>
                    <span className="text-[11px] text-[#9CA3AF]">Fewer</span>
                    <input
                      type="range"
                      min={1}
                      max={4}
                      step={1}
                      value={synonymLevel}
                      onChange={(e) => setSynonymLevel(Number(e.target.value))}
                      className="w-20 accent-[#0F3C65] cursor-pointer"
                      aria-label="Synonym level"
                    />
                    <span className="text-[11px] text-[#9CA3AF]">More</span>
                  </div>
                </div>

                {/* Split-Pane Text Areas */}
                <div className="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-[#E5E7EB] min-h-[380px]">
                  {/* Left Pane: Input */}
                  <div className="flex flex-col p-4 relative">
                    <textarea
                      value={inputText}
                      onChange={(e) => setInputText(e.target.value)}
                      placeholder='To rewrite text, enter or paste it here and press "Paraphrase."'
                      className="w-full flex-1 min-h-[280px] resize-none border-0 focus:outline-none text-[15px] leading-relaxed text-[#1F2937] placeholder:text-[#9CA3AF]"
                    />

                    {/* Empty State Quick Actions */}
                    {!inputText && (
                      <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
                        <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-2.5 mt-16">
                          <button
                            onClick={handlePaste}
                            className="flex items-center gap-1.5 px-4 py-2 rounded-full border border-[#D1D5DB] bg-white hover:bg-[#F9FAFB] text-xs font-semibold text-[#374151] shadow-xs transition cursor-pointer"
                          >
                            <ClipboardPaste className="w-3.5 h-3.5 text-[#0F3C65]" />
                            Paste Text
                          </button>
                          {SAMPLE_TEXTS.map((s) => (
                            <button
                              key={s.label}
                              onClick={() => {
                                setInputText(s.text);
                                runParaphrase(s.text, mode, synonymLevel, seedOffset);
                              }}
                              className="flex items-center gap-1.5 px-4 py-2 rounded-full border border-[#F3E299] bg-[#FFF9DC] hover:bg-[#FFF2BA] text-xs font-semibold text-[#0F3C65] transition cursor-pointer"
                            >
                              <Sparkles className="w-3.5 h-3.5" />
                              Try {s.label} Sample
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Left Pane Footer */}
                    <div className="pt-3 mt-2 border-t border-[#F3F4F6] flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <input
                          ref={fileInputRef}
                          type="file"
                          accept=".txt,.md,.docx,.pdf"
                          onChange={handleFileUpload}
                          className="hidden"
                        />
                        <button
                          onClick={() => fileInputRef.current?.click()}
                          title="Upload TXT, Markdown, DOCX or PDF"
                          className="flex items-center gap-1 text-xs font-medium text-[#4B5563] hover:text-[#111827] px-2.5 py-1.5 rounded-md hover:bg-[#F3F4F6] transition cursor-pointer"
                        >
                          <Upload className="w-3.5 h-3.5" />
                          <span className="hidden sm:inline">Upload Doc</span>
                        </button>
                        {inputText && (
                          <button
                            onClick={() => {
                              setInputText('');
                              setResult(null);
                              setActiveToken(null);
                            }}
                            title="Clear text"
                            className="p-1.5 text-[#6B7280] hover:text-[#DC2626] hover:bg-[#FEF2F2] rounded-md transition cursor-pointer"
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        )}
                        <span className="text-xs text-[#6B7280] ml-1">
                          {inputWordCount} {inputWordCount === 1 ? 'word' : 'words'}
                        </span>
                      </div>

                      <button
                        onClick={() => (result ? handleRephrase() : runParaphrase())}
                        disabled={!inputText.trim() || isParaphrasing}
                        className="bg-[#0F3C65] hover:bg-[#0B2E4E] disabled:bg-[#7A95AE] text-white font-semibold text-sm px-6 py-2 rounded-full shadow-sm transition flex items-center gap-2 cursor-pointer disabled:cursor-not-allowed"
                      >
                        {isParaphrasing ? (
                          <>
                            <RefreshCw className="w-4 h-4 animate-spin" />
                            Paraphrasing...
                          </>
                        ) : result ? (
                          <>
                            <RefreshCw className="w-4 h-4" />
                            Rephrase
                          </>
                        ) : (
                          'Paraphrase'
                        )}
                      </button>
                    </div>
                  </div>

                  {/* Right Pane: Output */}
                  <div className="flex flex-col p-4 bg-[#FCFCFD] relative">
                    <div className="flex-1 min-h-[280px] text-[15px] leading-relaxed text-[#1F2937] whitespace-pre-wrap">
                      {!result ? (
                        <span className="text-[#9CA3AF]">
                          Your paraphrased text will appear here. Click any highlighted word to see synonyms.
                        </span>
                      ) : (
                        result.tokens.map((tok) => {
                          if (!tok.changed || !showHighlights) {
                            return <span key={tok.id}>{tok.text}</span>;
                          }
                          const colorClass =
                            tok.changeType === 'synonym'
                              ? 'text-[#D9534F] hover:bg-[#FDECEC] border-b border-dotted border-[#D9534F]'
                              : 'text-[#6C5CE7] hover:bg-[#F0EEFF] border-b border-dotted border-[#6C5CE7]';
                          return (
                            <span
                              key={tok.id}
                              onClick={(e) => {
                                const rect = e.currentTarget.getBoundingClientRect();
                                setActiveToken({ token: tok, rect });
                              }}
                              className={`cursor-pointer rounded-xs px-0.5 transition ${colorClass}`}
                              title="Click for synonyms"
                            >
                              {tok.text}
                            </span>
                          );
                        })
                      )}
                    </div>

                    {/* Right Pane Footer */}
                    <div className="pt-3 mt-2 border-t border-[#F3F4F6] flex items-center justify-between gap-2 flex-wrap">
                      <div className="flex items-center gap-2 text-xs text-[#6B7280]">
                        {result && (
                          <>
                            <span>
                              {result.stats.paraphrasedWords} words · {result.stats.sentences} sentences
                            </span>
                            <span className="bg-[#FFF2BA] text-[#0F3C65] font-semibold px-2 py-0.5 rounded-full">
                              {result.stats.changePercentage}% changed
                            </span>
                          </>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5">
                        <button
                          onClick={() => setShowHighlights(!showHighlights)}
                          title={showHighlights ? 'Hide color highlights' : 'Show color highlights'}
                          className="p-1.5 text-[#6B7280] hover:text-[#111827] hover:bg-[#F3F4F6] rounded-md transition cursor-pointer"
                        >
                          {showHighlights ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
                        </button>
                        <button
                          onClick={() => setShowStatsModal(true)}
                          disabled={!result}
                          title="Statistics"
                          className="p-1.5 text-[#6B7280] hover:text-[#111827] hover:bg-[#F3F4F6] rounded-md transition disabled:opacity-40 cursor-pointer"
                        >
                          <BarChart2 className="w-4 h-4" />
                        </button>
                        <button
                          onClick={handleDownload}
                          disabled={!result}
                          title="Export .txt"
                          className="p-1.5 text-[#6B7280] hover:text-[#111827] hover:bg-[#F3F4F6] rounded-md transition disabled:opacity-40 cursor-pointer"
                        >
                          <Download className="w-4 h-4" />
                        </button>
                        <button
                          onClick={handleCopy}
                          disabled={!result}
                          className="flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-full border border-[#D1D5DB] bg-white hover:bg-[#F3F4F6] text-[#374151] disabled:opacity-40 transition cursor-pointer"
                        >
                          {copied ? (
                            <>
                              <Check className="w-3.5 h-3.5 text-[#0F3C65]" />
                              Copied!
                            </>
                          ) : (
                            <>
                              <Copy className="w-3.5 h-3.5" />
                              Copy
                            </>
                          )}
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Legend */}
              <div className="flex items-center justify-center gap-6 text-xs text-[#6B7280] pt-1">
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-[#D9534F]" />
                  Changed Words (Click for synonyms)
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-[#6C5CE7]" />
                  Structural / Phrase Changes
                </span>
              </div>
            </div>
          )}
        </main>
      </div>

      {/* Interactive Synonym Popover */}
      {activeToken && (
        <div
          className="fixed inset-0 z-40"
          onClick={() => setActiveToken(null)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              top: Math.min(window.innerHeight - 220, activeToken.rect.bottom + 6),
              left: Math.min(window.innerWidth - 220, Math.max(12, activeToken.rect.left)),
            }}
            className="fixed z-50 w-52 bg-white border border-[#E5E7EB] rounded-xl shadow-lg p-2"
          >
            <div className="text-[11px] font-semibold text-[#6B7280] px-2 py-1 border-b border-[#F3F4F6] flex items-center justify-between">
              <span>Synonyms</span>
              <ChevronDown className="w-3 h-3" />
            </div>
            <div className="max-h-44 overflow-y-auto py-1 space-y-0.5">
              {activeToken.token.alternatives?.map((alt, idx) => (
                <button
                  key={`${alt}-${idx}`}
                  onClick={() => handleSwapSynonym(activeToken.token.id, alt)}
                  className="w-full text-left px-2.5 py-1.5 text-xs rounded-md hover:bg-[#FFF2BA] hover:text-[#0F3C65] font-medium text-[#1F2937] flex items-center justify-between cursor-pointer"
                >
                  <span>{alt}</span>
                  {activeToken.token.original &&
                    alt.toLowerCase() === activeToken.token.original.toLowerCase() && (
                      <span className="text-[10px] text-[#9CA3AF]">original</span>
                    )}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Compare Modes Modal */}
      {showCompareModal && (
        <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-4xl w-full max-h-[85vh] flex flex-col shadow-xl overflow-hidden">
            <div className="px-5 py-4 border-b border-[#E5E7EB] flex items-center justify-between">
              <h3 className="font-bold text-base text-[#111827] flex items-center gap-2">
                <Columns2 className="w-4 h-4 text-[#0F3C65]" />
                Compare Modes
              </h3>
              <button
                onClick={() => setShowCompareModal(false)}
                className="p-1 text-[#6B7280] hover:text-[#111827] rounded-md cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="p-5 overflow-y-auto grid grid-cols-1 md:grid-cols-2 gap-4">
              {(['Standard', 'Fluency', 'Formal', 'Creative'] as ParaphraseMode[]).map((m) => {
                const preview = paraphraseText(
                  inputText || SAMPLE_TEXTS[0].text,
                  m,
                  synonymLevel,
                  frozenWords,
                  seedOffset
                );
                return (
                  <div key={m} className="border border-[#E5E7EB] rounded-xl p-4 bg-[#FAFAFA]">
                    <div className="flex items-center justify-between mb-2">
                      <span className="font-semibold text-sm text-[#0F3C65]">{m}</span>
                      <button
                        onClick={() => {
                          setMode(m);
                          setShowCompareModal(false);
                        }}
                        className="text-xs font-semibold text-[#0F3C65] hover:underline cursor-pointer"
                      >
                        Use this mode
                      </button>
                    </div>
                    <p className="text-xs leading-relaxed text-[#374151]">{preview.plainText}</p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Statistics Modal */}
      {showStatsModal && result && (
        <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-md w-full shadow-xl overflow-hidden">
            <div className="px-5 py-4 border-b border-[#E5E7EB] flex items-center justify-between">
              <h3 className="font-bold text-base text-[#111827] flex items-center gap-2">
                <BarChart2 className="w-4 h-4 text-[#0F3C65]" />
                Text Statistics
              </h3>
              <button
                onClick={() => setShowStatsModal(false)}
                className="p-1 text-[#6B7280] hover:text-[#111827] rounded-md cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="p-5 grid grid-cols-2 gap-3">
              <div className="bg-[#F8F9FA] p-3 rounded-xl border border-[#E5E7EB]">
                <div className="text-xs text-[#6B7280]">Original Words</div>
                <div className="text-xl font-bold text-[#111827]">{result.stats.originalWords}</div>
              </div>
              <div className="bg-[#F8F9FA] p-3 rounded-xl border border-[#E5E7EB]">
                <div className="text-xs text-[#6B7280]">Paraphrased Words</div>
                <div className="text-xl font-bold text-[#111827]">{result.stats.paraphrasedWords}</div>
              </div>
              <div className="bg-[#FFF2BA] p-3 rounded-xl border border-[#F3E299]">
                <div className="text-xs text-[#0F3C65]">Words Changed</div>
                <div className="text-xl font-bold text-[#0F3C65]">
                  {result.stats.changedCount} ({result.stats.changePercentage}%)
                </div>
              </div>
              <div className="bg-[#F8F9FA] p-3 rounded-xl border border-[#E5E7EB]">
                <div className="text-xs text-[#6B7280]">Sentences / Chars</div>
                <div className="text-xl font-bold text-[#111827]">
                  {result.stats.sentences} / {result.stats.characters}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
      {/* Ollama & Local Dataset Modal */}
      {showModelModal && (
        <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-2xl w-full max-h-[85vh] flex flex-col shadow-xl overflow-hidden">
            <div className="px-5 py-4 bg-[#0F3C65] text-white flex items-center justify-between">
              <h3 className="font-bold text-base flex items-center gap-2">
                <Bot className="w-4 h-4 text-[#FFF2BA]" />
                Ollama &amp; Local Dataset Training
              </h3>
              <button
                onClick={() => setShowModelModal(false)}
                className="p-1 text-[#FFF2BA] hover:text-white rounded-md cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="p-5 overflow-y-auto space-y-5">
              <div className="p-3.5 rounded-xl bg-[#FFF2BA] border border-[#F3E299] flex items-center justify-between">
                <div>
                  <div className="text-xs font-semibold text-[#0F3C65]">ML Backend Status</div>
                  <div className="text-sm font-bold text-[#0F3C65]">
                    {ollamaStatus.connected
                      ? `Ollama Connected (${ollamaStatus.activeModel})`
                      : 'Local Humanizer Engine Active (Ollama not detected on 127.0.0.1:11434)'}
                  </div>
                </div>
                <span
                  className={`px-2.5 py-1 rounded-full text-xs font-semibold ${
                    ollamaStatus.connected ? 'bg-emerald-600 text-white' : 'bg-[#0F3C65] text-[#FFF2BA]'
                  }`}
                >
                  {ollamaStatus.connected ? 'Online' : 'Local Mode'}
                </span>
              </div>

              <form onSubmit={saveTrainingPair} className="space-y-3 border border-[#E5E7EB] rounded-xl p-4">
                <div className="text-sm font-bold text-[#0F3C65]">Add Training Pair to Local Dataset</div>
                <textarea
                  value={trainOriginal}
                  onChange={(e) => setTrainOriginal(e.target.value)}
                  placeholder="AI-generated / Original text..."
                  className="w-full border border-[#D1D5DB] rounded-lg p-2.5 text-xs min-h-[70px] focus:outline-none focus:border-[#0F3C65]"
                />
                <textarea
                  value={trainHumanized}
                  onChange={(e) => setTrainHumanized(e.target.value)}
                  placeholder="Humanized / Target text..."
                  className="w-full border border-[#D1D5DB] rounded-lg p-2.5 text-xs min-h-[70px] focus:outline-none focus:border-[#0F3C65]"
                />
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-emerald-700">{trainSavedMsg}</span>
                  <button
                    type="submit"
                    className="bg-[#0F3C65] hover:bg-[#0B2E4E] text-white text-xs font-semibold px-4 py-2 rounded-full cursor-pointer"
                  >
                    Save to Dataset
                  </button>
                </div>
              </form>

              <div>
                <div className="text-xs font-semibold text-[#6B7280] mb-2">
                  Saved Dataset Entries ({datasetEntries.length})
                </div>
                {datasetEntries.length === 0 ? (
                  <div className="text-xs text-[#9CA3AF] italic">No training pairs saved yet.</div>
                ) : (
                  <div className="space-y-2 max-h-40 overflow-y-auto">
                    {datasetEntries.map((entry) => (
                      <div key={entry.id} className="p-2.5 rounded-lg bg-[#F8F9FA] border border-[#E5E7EB] text-xs">
                        <div className="text-[#6B7280] truncate">Original: {entry.original}</div>
                        <div className="text-[#0F3C65] font-medium truncate">Humanized: {entry.humanized}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
