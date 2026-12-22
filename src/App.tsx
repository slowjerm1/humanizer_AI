import React, { useState, useRef, useEffect } from 'react';
import TrainingWorkbench from './components/TrainingWorkbench';
import AcademicWorkspace from './components/AcademicWorkspace';
import OperationsConsole from './components/OperationsConsole';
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
  AlertTriangle,
} from 'lucide-react';
import {
  paraphraseText,
  type ParaphraseMode,
  type ParaphraseResult,
  type ParaphraseToken,
} from './utils/paraphraser';
import { makeReference, REFERENCE_STYLES, REFERENCE_TYPES } from './utils/references';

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
  | 'Academic Studio'
  | 'Operations';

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
  { id: 'Humanize', label: 'Humanize' },
  { id: 'Journal', label: 'Journal Style' },
  { id: 'Critical Literature Review', label: 'Critical Literature Review' },
];

const LANGUAGES = ['English (UK)', 'English (US)'];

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

// A distinct icon per external detector so each row in the projection panel is
// scannable at a glance (GPTZero, Turnitin, Copyleaks, and so on).
const DETECTOR_ICONS: Record<string, typeof Zap> = {
  gptzero: Zap,
  originality: ScanSearch,
  turnitin: GraduationCap,
  copyleaks: Copy,
  winston: BarChart2,
  sapling: FileText,
  zerogpt: Bot,
  writer: Sparkles,
};

type DetectionSignal = {
  key: string;
  label: string;
  value: number;
  weight: number;
  detail: string;
};

type DetectionReport = {
  aiScore: number;
  humanScore: number;
  mixedScore: number;
  probabilities: {
    ai_generated: number;
    ai_assisted_or_paraphrased: number;
    likely_human: number;
  };
  verdict: string;
  confidence: string;
  margin: number;
  lowerBound: number;
  upperBound: number;
  modelVersion: string;
  wordCount: number;
  triggers: string[];
  signals: DetectionSignal[];
  flaggedPhrases: string[];
  sentences: { text: string; aiProbability: number; reason: string }[];
  attribution: {
    confidence: string;
    family: string;
    cueCount: number;
    cues: string[];
    summary: string;
    note: string;
    source: string;
  } | null;
  calibration: {
    active: boolean;
    metrics: Record<string, any> | null;
  };
  externalChecks: {
    id: string;
    label: string;
    kind: string;
    ok: boolean;
    aiScore: number | null;
    verdict: string | null;
    detail: string;
    error: string | null;
  }[];
  perplexity: {
    available: boolean;
    model: string;
    perplexity: number | null;
    band: string | null;
    tokens: number | null;
    note: string | null;
    error: string | null;
  } | null;
  flags: {
    index: number;
    quote: string;
    label: string;
    score: number;
    signals: string[];
  }[];
  benchmark: {
    accuracyPercent: number;
    falsePositiveRate: number | null;
    falseNegativeRate: number | null;
    dataset: string;
    samples: number | null;
  } | null;
  transformer: {
    available: boolean;
    model: string | null;
    score: number | null;
    ensemble: boolean;
    weight: number;
    baseScore: number;
    note: string | null;
  } | null;
  challenge: {
    signal: string;
    label: string;
    value: number;
    direction: string;
    detail: string;
    reference: {
      observed: number;
      human: number;
      ai: number;
      unit: string;
      nearer: string;
    } | null;
    note: string;
  }[];
  detectorProjection: {
    approach: string;
    baseScore: number;
    band: number;
    range: { low: number; high: number };
    detectors: {
      id: string;
      label: string;
      family: string;
      projected: number;
      low: number;
      high: number;
      delta: number;
      rationale: string;
      drivers: { signal: string; value: number }[];
    }[];
    note: string;
  } | null;
};

const mapPythonDetection = (report: any): DetectionReport => {
  // The backend returns a three-way split (AI-generated / AI-assisted / human)
  // plus an uncertainty band and a weak style-attribution block. Carry all of
  // it through instead of collapsing to a single binary score.
  const probs = report.probabilities || {};
  const aiGenerated = Number(probs.ai_generated ?? report.score ?? 0) || 0;
  const mixed = Number(probs.ai_assisted_or_paraphrased ?? 0) || 0;
  const human = Number(probs.likely_human ?? 0) || 0;
  const uncertainty = report.uncertainty || {};
  const rawAttribution = report.attribution || null;
  const calibration = report.calibration || {};
  const signals: DetectionSignal[] = (report.signals || []).map((signal: any) => ({
    key: String(signal.key || ''),
    label: String(signal.label || signal.key || ''),
    value: Number(signal.value ?? 0) || 0,
    weight: Number(signal.weight ?? 0) || 0,
    detail: String(signal.detail || ''),
  }));
  return {
    aiScore: Number((Number(report.score ?? 0) || 0).toFixed(2)),
    humanScore: Number(human.toFixed(2)),
    mixedScore: Number(mixed.toFixed(2)),
    probabilities: {
      ai_generated: Number(aiGenerated.toFixed(1)),
      ai_assisted_or_paraphrased: Number(mixed.toFixed(1)),
      likely_human: Number(human.toFixed(1)),
    },
    verdict: report.category || 'Uncertain',
    confidence: String(uncertainty.confidence || 'low'),
    margin: Number(uncertainty.margin ?? 0) || 0,
    lowerBound: Number(uncertainty.lower_bound ?? 0) || 0,
    upperBound: Number(uncertainty.upper_bound ?? 100) || 0,
    modelVersion: String(report.model?.version || 'HAI-DX'),
    wordCount: Number(report.metadata?.word_count ?? 0) || 0,
    triggers: (report.analysis || [])
      .map((item: any) =>
        typeof item === 'string' ? item : item.text || item.detail || item.label || ''
      )
      .filter(Boolean),
    signals,
    flaggedPhrases: signals.filter((signal) => signal.value >= 0.55).map((signal) => signal.label),
    sentences: (report.sentences || []).map((sentence: any) => ({
      text: sentence.text,
      aiProbability: Number((Number(sentence.score ?? 0) || 0).toFixed(1)),
      reason: sentence.label || 'Linguistic signal',
    })),
    attribution: rawAttribution
      ? {
          confidence: String(rawAttribution.confidence || 'none'),
          family: String(rawAttribution.family || 'indeterminate'),
          cueCount: Number(rawAttribution.cue_count ?? 0) || 0,
          cues: Array.isArray(rawAttribution.cues)
            ? rawAttribution.cues.map((cue: any) => String(cue))
            : [],
          summary: String(rawAttribution.summary || ''),
          note: String(rawAttribution.note || ''),
          source: String(rawAttribution.source || 'heuristic_cues'),
        }
      : null,
    calibration: {
      active: Boolean(calibration.active),
      metrics: (calibration.metrics as Record<string, any> | undefined) || null,
    },
    externalChecks: (report.external_checks || []).map((item: any) => ({
      id: String(item.id || ''),
      label: String(item.label || item.id || ''),
      kind: String(item.kind || ''),
      ok: Boolean(item.ok),
      aiScore:
        item.ai_score === null || item.ai_score === undefined ? null : Number(item.ai_score),
      verdict: item.verdict ? String(item.verdict) : null,
      detail: String(item.detail || ''),
      error: item.error ? String(item.error) : null,
    })),
    perplexity: report.perplexity
      ? {
          available: Boolean(report.perplexity.available),
          model: String(report.perplexity.model || 'gpt2'),
          perplexity:
            report.perplexity.perplexity === null || report.perplexity.perplexity === undefined
              ? null
              : Number(report.perplexity.perplexity),
          band: report.perplexity.band ? String(report.perplexity.band) : null,
          tokens:
            report.perplexity.tokens === null || report.perplexity.tokens === undefined
              ? null
              : Number(report.perplexity.tokens),
          note: report.perplexity.note ? String(report.perplexity.note) : null,
          error: report.perplexity.error ? String(report.perplexity.error) : null,
        }
      : null,
    flags: (report.flags || []).map((flag: any) => ({
      index: Number(flag.index ?? 0) || 0,
      quote: String(flag.quote || ''),
      label: String(flag.label || 'mixed'),
      score: Number(flag.score ?? 0) || 0,
      signals: Array.isArray(flag.signals) ? flag.signals.map((name: any) => String(name)) : [],
    })),
    benchmark: report.benchmark
      ? {
          accuracyPercent: Number(report.benchmark.accuracy_percent ?? 0) || 0,
          falsePositiveRate:
            report.benchmark.false_positive_rate === null ||
            report.benchmark.false_positive_rate === undefined
              ? null
              : Number(report.benchmark.false_positive_rate),
          falseNegativeRate:
            report.benchmark.false_negative_rate === null ||
            report.benchmark.false_negative_rate === undefined
              ? null
              : Number(report.benchmark.false_negative_rate),
          dataset: String(report.benchmark.dataset || 'internal test'),
          samples: Number(report.benchmark.samples ?? report.benchmark.size ?? report.benchmark.n ?? 0) || null,
        }
      : null,
    transformer: report.transformer
      ? {
          available: Boolean(report.transformer.available),
          model: report.transformer.model ? String(report.transformer.model) : null,
          score:
            report.transformer.score === null || report.transformer.score === undefined
              ? null
              : Number(report.transformer.score),
          ensemble: Boolean(report.transformer.ensemble),
          weight: Number(report.transformer.weight ?? 0) || 0,
          baseScore: Number(report.transformer.base_score ?? 0) || 0,
          note: report.transformer.note ? String(report.transformer.note) : null,
        }
      : null,
    challenge: (report.challenge || []).map((point: any) => ({
      signal: String(point.signal || ''),
      label: String(point.label || point.signal || ''),
      value: Number(point.value ?? 0) || 0,
      direction: String(point.direction || 'borderline'),
      detail: String(point.detail || ''),
      reference: point.reference
        ? {
            observed: Number(point.reference.observed ?? 0) || 0,
            human: Number(point.reference.human ?? 0) || 0,
            ai: Number(point.reference.ai ?? 0) || 0,
            unit: String(point.reference.unit || ''),
            nearer: String(point.reference.nearer || 'human'),
          }
        : null,
      note: String(point.note || ''),
    })),
    detectorProjection: report.detector_projection
      ? {
          approach: String(report.detector_projection.approach || 'modeled_estimate'),
          baseScore: Number(report.detector_projection.base_score ?? 0) || 0,
          band: Number(report.detector_projection.band ?? 0) || 0,
          range: {
            low: Number(report.detector_projection.range?.low ?? 0) || 0,
            high: Number(report.detector_projection.range?.high ?? 0) || 0,
          },
          detectors: (report.detector_projection.detectors || []).map((item: any) => ({
            id: String(item.id || ''),
            label: String(item.label || item.id || ''),
            family: String(item.family || ''),
            projected: Number(item.projected ?? 0) || 0,
            low: Number(item.low ?? 0) || 0,
            high: Number(item.high ?? 0) || 0,
            delta: Number(item.delta ?? 0) || 0,
            rationale: String(item.rationale || ''),
            drivers: (item.drivers || []).map((driver: any) => ({
              signal: String(driver.signal || ''),
              value: Number(driver.value ?? 0) || 0,
            })),
          })),
          note: String(report.detector_projection.note || ''),
        }
      : null,
  };
};

const SemiGauge = ({ value, label }: { value: number; label: string }) => {
  const radius = 80;
  const centre = 100;
  const semicircle = Math.PI * radius;
  const clamped = Math.max(0, Math.min(100, value));
  const filled = (clamped / 100) * semicircle;
  const arc = `M ${centre - radius} ${centre} A ${radius} ${radius} 0 0 1 ${centre + radius} ${centre}`;
  return (
    <div className="relative mx-auto w-full max-w-[240px]">
      <svg
        viewBox="0 0 200 116"
        className="w-full"
        role="img"
        aria-label={`AI GPT score ${clamped.toFixed(0)} percent`}
      >
        <defs>
          <linearGradient id="haiGaugeGradient" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#22C55E" />
            <stop offset="45%" stopColor="#EAB308" />
            <stop offset="72%" stopColor="#F59E0B" />
            <stop offset="100%" stopColor="#EF4444" />
          </linearGradient>
        </defs>
        <path d={arc} fill="none" stroke="#E5E7EB" strokeWidth="15" strokeLinecap="round" />
        <path
          d={arc}
          fill="none"
          stroke="url(#haiGaugeGradient)"
          strokeWidth="15"
          strokeLinecap="round"
          strokeDasharray={`${filled} ${semicircle}`}
        />
      </svg>
      <div className="absolute inset-x-0 bottom-[6%] flex flex-col items-center">
        <span className="text-3xl font-bold leading-none text-[#111827]">
          {clamped.toFixed(0)}%
        </span>
        <span className="mt-1 text-[10px] font-semibold uppercase tracking-wide text-[#6B7280]">
          {label}
        </span>
      </div>
    </div>
  );
};

const ProbabilityRow = ({
  dotClass,
  label,
  value,
}: {
  dotClass: string;
  label: string;
  value: number;
}) => (
  <div className="flex items-center justify-between text-xs">
    <span className="flex items-center gap-2 text-[#374151]">
      <span className={`h-2.5 w-2.5 rounded-full ${dotClass}`} />
      {label}
    </span>
    <span className="font-semibold text-[#111827]">{value.toFixed(0)}%</span>
  </div>
);

type WriterSelection =
  | { kind: 'engine' }
  | { kind: 'local'; model: string }
  | { kind: 'crew'; model: string }
  | { kind: 'cloud'; provider: string; model: string };

type CloudProviderStatus = {
  id: string;
  label: string;
  configured: boolean;
  api_key_env: string;
  default_model: string;
  models: string[];
  note?: string;
};

type ModelsStatus = {
  local_llm: {
    name: string;
    available: boolean;
    default_model: string;
    models: string[];
  };
  crew_llm?: {
    name: string;
    installed: boolean;
    available: boolean;
    host?: string;
    default_model?: string;
    install?: string;
  };
  cloud_llm: {
    default_provider: string;
    providers: CloudProviderStatus[];
  };
};

export default function App() {
  const [activeTool, setActiveTool] = useState<SidebarTool>('Paraphraser');
  const [language, setLanguage] = useState('English (UK)');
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
  const [showSettingsPanel, setShowSettingsPanel] = useState(false);
  const [showAccountPanel, setShowAccountPanel] = useState(false);
  const [datasetEntries, setDatasetEntries] = useState<
    { id: string; original: string; humanized: string; createdAt: string }[]
  >([]);
  const [trainOriginal, setTrainOriginal] = useState('');
  const [trainHumanized, setTrainHumanized] = useState('');
  const [trainSavedMsg, setTrainSavedMsg] = useState('');

  // AI Detector, Writing Assistant, Grammar, Summarizer states
  const [toolInput, setToolInput] = useState('');
  const [translationTarget, setTranslationTarget] = useState('French');
  const [translationResult, setTranslationResult] = useState('');
  const [translationLoading, setTranslationLoading] = useState(false);
  const [plagiarismSourceName, setPlagiarismSourceName] = useState('Reference source');
  const [plagiarismSourceText, setPlagiarismSourceText] = useState('');
  const [plagiarismResult, setPlagiarismResult] = useState<any>(null);
  const [citationAuthor, setCitationAuthor] = useState('');
  const [citationYear, setCitationYear] = useState('');
  const [citationTitle, setCitationTitle] = useState('');
  const [citationPublication, setCitationPublication] = useState('');
  const [citationDoi, setCitationDoi] = useState('');
  const [citationStyle, setCitationStyle] = useState<string>('Harvard');
  const [citationType, setCitationType] = useState<string>('Journal article');
  const [citationResult, setCitationResult] = useState('');
  const toolInputRef = useRef(toolInput);
  useEffect(() => { toolInputRef.current = toolInput; }, [toolInput]);
  // Refs for the inline-highlight overlay in the pasted-text pane. The backdrop
  // mirrors the textarea's text so flagged sentences can be marked in place
  // while the textarea itself keeps focus, selection and typing behaviour.
  const editorTextareaRef = useRef<HTMLTextAreaElement | null>(null);
  const editorBackdropRef = useRef<HTMLDivElement | null>(null);
  const [sentenceRewrites, setSentenceRewrites] = useState<Record<number, { original: string; rewritten: string; loading: boolean; error?: string; applied?: boolean; previousText?: string }>>({});
  const [uiNotice, setUiNotice] = useState('');
  const [isReadingFile, setIsReadingFile] = useState(false);
  const [aiResult, setAiResult] = useState<DetectionReport | null>(null);
  const [detectorTab, setDetectorTab] = useState<'overview' | 'details' | 'evidence'>('overview');
  const [lastRewriteDelta, setLastRewriteDelta] = useState<{
    before: number;
    after: number;
    beforeHuman: number;
    afterHuman: number;
    engine: string | null;
    model: string | null;
    usedCloud: boolean;
    semantic: { available: boolean; score: number | null; verdict: string | null } | null;
    grammar: { available: boolean; issueCount: number } | null;
    perplexity: { before: number | null; after: number | null } | null;
  } | null>(null);
  const [feedbackState, setFeedbackState] = useState<{ busy: boolean; message?: string }>({ busy: false });
  const [feedbackStats, setFeedbackStats] = useState<{
    counts: { ai: number; human: number; mixed: number };
    total: number;
    trainable: boolean;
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
  const [toolLoading, setToolLoading] = useState(false);
  const [showRewriteMenu, setShowRewriteMenu] = useState(false);
  const [showMoreModes, setShowMoreModes] = useState(false);
  const [ollamaStatus, setOllamaStatus] = useState<{ connected: boolean; activeModel: string }>({
    connected: false,
    activeModel: 'local-engine',
  });
  const [modelsStatus, setModelsStatus] = useState<ModelsStatus | null>(null);
  const [writerSelection, setWriterSelection] = useState<WriterSelection>({ kind: 'engine' });
  const [cloudModelOverride, setCloudModelOverride] = useState('');
  // True when the user chose "Custom model id…" instead of a listed model.
  const [cloudCustom, setCloudCustom] = useState(false);
  const [providerTest, setProviderTest] = useState<Record<string, { loading: boolean; ok?: boolean; message?: string }>>({});
  const modelsLoadedRef = useRef(false);
  const writerChosenRef = useRef(false);

  useEffect(() => {
    fetch('/api/ollama/status')
      .then((r) => r.json())
      .then((data) => setOllamaStatus({ connected: !!data.connected, activeModel: data.activeModel || 'local-engine' }))
      .catch(() => {});
  }, []);

  useEffect(() => {
    // Load once on mount, then refresh each time the model dialog is opened.
    if (modelsLoadedRef.current && !showModelModal) return;
    let cancelled = false;
    fetch('/api/v1/models/status')
      .then((r) => r.json())
      .then((data: ModelsStatus) => {
        if (cancelled) return;
        modelsLoadedRef.current = true;
        setModelsStatus(data);
        // Preserve the existing behaviour: use the local Ollama model when one is
        // available, unless the user has already picked a writer explicitly.
        if (!writerChosenRef.current && data.local_llm.available && data.local_llm.models.length > 0) {
          const preferred = data.local_llm.models.includes(data.local_llm.default_model)
            ? data.local_llm.default_model
            : data.local_llm.models[0];
          setWriterSelection({ kind: 'local', model: preferred });
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [showModelModal]);

  // Derive the writer fields for every /api/v1 writing request from the
  // current selection so the UI and the request body can never disagree.
  const writerRequestFields = (() => {
    if (writerSelection.kind === 'local') {
      return { use_local_llm: true, use_cloud_llm: false, use_crew: false, llm_provider: undefined, llm_model: writerSelection.model };
    }
    if (writerSelection.kind === 'crew') {
      return { use_local_llm: false, use_cloud_llm: false, use_crew: true, llm_provider: undefined, llm_model: writerSelection.model };
    }
    if (writerSelection.kind === 'cloud') {
      const provider = modelsStatus?.cloud_llm.providers.find((item) => item.id === writerSelection.provider);
      const model = cloudModelOverride.trim() || writerSelection.model || provider?.default_model || '';
      return { use_local_llm: false, use_cloud_llm: true, use_crew: false, llm_provider: writerSelection.provider, llm_model: model };
    }
    return { use_local_llm: false, use_cloud_llm: false, use_crew: false, llm_provider: undefined, llm_model: undefined };
  })();

  const activeCloudProvider = writerSelection.kind === 'cloud'
    ? modelsStatus?.cloud_llm.providers.find((item) => item.id === writerSelection.provider)
    : undefined;
  const activeWriterLabel =
    writerSelection.kind === 'local'
      ? `Local Ollama (${writerSelection.model})`
      : writerSelection.kind === 'crew'
        ? `CrewAI Multi-Agent (${writerSelection.model})`
        : writerSelection.kind === 'cloud'
          ? `Cloud - ${activeCloudProvider ? activeCloudProvider.label.split('(')[0].trim() : writerSelection.provider} (third-party)`
          : 'Local Humanizer Engine';

  // Compact label + status dot for the header pill, so the header always
  // reflects the writer that will actually be used (not just Ollama).
  const writerModelLabel =
    writerSelection.kind === 'cloud'
      ? cloudModelOverride.trim() || writerSelection.model || activeCloudProvider?.default_model || ''
      : writerSelection.kind === 'local'
        ? writerSelection.model
        : writerSelection.kind === 'crew'
          ? writerSelection.model
          : '';
  const writerPillLabel =
    writerSelection.kind === 'local'
      ? `Ollama: ${writerSelection.model}`
      : writerSelection.kind === 'crew'
        ? `CrewAI: ${writerSelection.model}`
        : writerSelection.kind === 'cloud'
          ? `${activeCloudProvider ? activeCloudProvider.label.replace(/\s*\(.*\)\s*$/, '').trim() : writerSelection.provider}${writerModelLabel ? ` · ${writerModelLabel}` : ''}`
          : 'Local Humanizer Engine';
  const writerPillDot =
    writerSelection.kind === 'cloud' ? 'bg-emerald-600' : writerSelection.kind === 'local' || writerSelection.kind === 'crew' ? 'bg-amber-500' : 'bg-[#0F3C65]';

  // Human-readable name of the engine that produced a rewrite, for the
  // post-humanise result card.
  const describeWriterUsed = (engine: string | null, model: string | null, usedCloud: boolean): string => {
    if (usedCloud) {
      const provider = engine ? engine.replace(/^Cloud LLM\s*/i, '').trim() : 'cloud provider';
      return `Cloud · ${provider}${model ? ` · ${model}` : ''}`;
    }
    if (engine && /ollama/i.test(engine)) return `Local Ollama${model ? ` · ${model}` : ''}`;
    return engine || 'Local Humanizer Engine';
  };

  const testProviderConnection = async (providerId: string, model?: string) => {
    setProviderTest((old) => ({ ...old, [providerId]: { loading: true } }));
    try {
      const response = await fetch('/api/v1/models/test-provider', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider: providerId, model: model || undefined }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Connection test failed.');
      setProviderTest((old) => ({ ...old, [providerId]: { loading: false, ok: Boolean(data.ok), message: String(data.message || '') } }));
    } catch (error) {
      setProviderTest((old) => ({ ...old, [providerId]: { loading: false, ok: false, message: error instanceof Error ? error.message : 'Connection test failed.' } }));
    }
  };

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
      // Mirror the source/target pair into the Python dataset: the source is
      // labelled AI-generated and the reviewed rewrite is labelled human.
      const mirrored = await Promise.all([
        fetch('/api/v1/training/dataset/examples', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: trainOriginal, label: 'ai', input: trainOriginal, output: trainHumanized }),
        }),
        fetch('/api/v1/training/dataset/examples', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: trainHumanized, label: 'human' }),
        }),
      ]);
      setTrainOriginal('');
      setTrainHumanized('');
      setTrainSavedMsg(mirrored.every((response) => response.ok)
        ? 'Saved to the local dataset and Python training workspace.'
        : 'Saved to the existing dataset; Python sync was unavailable.');
      setTimeout(() => setTrainSavedMsg(''), 4000);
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
      if (['Humanize', 'Journal', 'Critical Literature Review'].includes(modeToUse)) {
        const apiMode = modeToUse === 'Humanize' ? 'human_written' : modeToUse === 'Journal' ? 'journal' : 'literature_review';
        const response = await fetch('/api/v1/write', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: textToUse, mode: apiMode, rewrite_level: levelToUse >= 4 ? 'max' : levelToUse <= 1 ? 'quality' : 'balanced', language: language === 'English (UK)' ? 'british_english' : 'american_english', preserve_meaning: true, preserve_citations: true, preserve_structure: true, preserve_technical_terms: true, ...writerRequestFields }),
        });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || 'The selected writing mode failed.');
        const output = String(payload.text || '');
        if (Array.isArray(payload.warnings) && payload.warnings.length) setUiNotice(payload.warnings.join(' '));
        const originalWords = textToUse.trim().split(/\s+/).filter(Boolean).length;
        const outputWords = output.trim().split(/\s+/).filter(Boolean).length;
        setResult({ tokens: [{ id: 'writing-mode-output', text: output, changed: output !== textToUse, changeType: 'structure' }], plainText: output, stats: { originalWords, paraphrasedWords: outputWords, changedCount: output === textToUse ? 0 : 1, changePercentage: output === textToUse ? 0 : 100, sentences: output.split(/[.!?]+/).filter((part: string) => part.trim()).length, characters: output.length } });
        return;
      }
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
    } catch (error) {
      if (['Humanize', 'Journal', 'Critical Literature Review'].includes(modeToUse)) {
        setUiNotice(error instanceof Error ? error.message : 'The Python writing service is unavailable.');
      } else {
        const res = paraphraseText(textToUse, modeToUse, levelToUse, frozenWords, offset);
        setResult(res);
      }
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
    e.target.value = '';
    if (!file) return;
    setIsReadingFile(true);
    setUiNotice('');
    try {
      let content: string;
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
        content = String(data.text);
      } else {
        content = await file.text();
      }
      setInputText(content);
      setResult(null);
      setActiveToken(null);
    } catch (error) {
      setUiNotice(`Could not open ${file.name}: ${error instanceof Error ? error.message : 'unknown error'}`);
    } finally {
      setIsReadingFile(false);
    }
  };

  const handleCopy = async () => {
    if (!result?.plainText) return;
    const success = await copyText(result.plainText);
    if (success) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    }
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
    { id: 'Academic Studio', icon: <GraduationCap className="w-4 h-4" />, label: 'Academic Studio' },
    { id: 'Operations', icon: <BarChart2 className="w-4 h-4" />, label: 'Operations' },
  ];

  const copyText = async (value: string) => {
    if (!value) return false;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(value);
      } else {
        const field = document.createElement('textarea');
        field.value = value;
        field.style.position = 'fixed';
        field.style.opacity = '0';
        document.body.appendChild(field);
        field.select();
        const copiedSuccessfully = document.execCommand('copy');
        field.remove();
        if (!copiedSuccessfully) throw new Error('Clipboard copy is not available in this browser.');
      }
      setUiNotice('Copied to clipboard.');
      window.setTimeout(() => setUiNotice(''), 2500);
      return true;
    } catch {
      setUiNotice('Copy was blocked by the browser. Select the text and copy it manually.');
      return false;
    }
  };

  const verifyEditedText = async (text: string) => {
    const response = await fetch('/api/v1/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      // include_external attaches independent cross-checks (local HF model and
      // any configured detector APIs). Unconfigured sources cost nothing.
      body: JSON.stringify({
        text,
        include_sentences: true,
        include_paragraphs: true,
        include_external: true,
      }),
    });
    const report = await response.json();
    if (!response.ok) throw new Error(report.detail || 'The updated text could not be rechecked.');
    const mapped = mapPythonDetection(report);
    setAiResult(mapped);
    return mapped;
  };

  const loadFeedbackStats = async () => {
    try {
      const response = await fetch('/api/v1/models/status');
      const data = await response.json();
      const feedback = data?.detection_engine?.feedback;
      if (feedback) setFeedbackStats(feedback);
    } catch {
      /* stats are optional; ignore failures */
    }
  };

  useEffect(() => {
    void loadFeedbackStats();
  }, []);

  const submitFeedback = async (label: 'ai' | 'human' | 'mixed') => {
    if (!toolInput.trim()) return;
    setFeedbackState({ busy: true });
    try {
      const response = await fetch('/api/v1/models/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: toolInput, label }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not record feedback.');
      setFeedbackStats(data);
      setFeedbackState({ busy: false, message: 'Thanks - your label was recorded for retraining.' });
    } catch (error) {
      setFeedbackState({
        busy: false,
        message: error instanceof Error ? error.message : 'Could not record feedback.',
      });
    }
  };

  const retrainFromFeedback = async () => {
    setFeedbackState({ busy: true });
    try {
      const response = await fetch('/api/v1/models/train-from-feedback', { method: 'POST' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Training failed.');
      const accuracy = data.metadata?.metrics?.accuracy;
      setFeedbackState({
        busy: false,
        message: `Detector retrained on ${data.examples} examples (holdout accuracy ${accuracy ?? 'n/a'}).`,
      });
      await loadFeedbackStats();
    } catch (error) {
      setFeedbackState({
        busy: false,
        message: error instanceof Error ? error.message : 'Training failed.',
      });
    }
  };

  const runAiDetector = async () => {
    if (!toolInput.trim()) return;
    setSentenceRewrites({});
    setLastRewriteDelta(null);
    setToolLoading(true);
    setUiNotice('');
    try {
      await verifyEditedText(toolInput);
    } catch (error) {
      setUiNotice(error instanceof Error ? error.message : 'AI detection failed. Check that the Python API is running.');
    } finally {
      setToolLoading(false);
    }
  };

  const paraphraseDetectedSentence = async (sentence: { text: string }, index: number) => {
    const original = sentence.text.trim();
    if (!original) return;
    const sourceSnapshot = toolInput;
    setSentenceRewrites((current) => ({ ...current, [index]: { original, rewritten: '', loading: true } }));
    setUiNotice('');
    try {
      const response = await fetch('/api/v1/paraphrase', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: original,
          mode: 'paraphrase',
          rewrite_level: 'balanced',
          language: language === 'English (UK)' ? 'british_english' : 'american_english',
          preserve_meaning: true,
          preserve_citations: true,
          preserve_structure: true,
          preserve_technical_terms: true,
          ...writerRequestFields,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Sentence paraphrasing failed.');
      const rewritten = String(data.text || '').trim();
      if (!rewritten) throw new Error('The paraphraser returned an empty sentence.');
      // Do not overwrite edits made while the paraphrase request was running.
      if (sourceSnapshot !== toolInputRef.current) throw new Error('The editor changed while this sentence was being rewritten. Run detection again.');
      // Locate this exact detected occurrence in document order. Starting from the
      // beginning can replace an earlier duplicate sentence by mistake.
      const detectedSentences = aiResult?.sentences || [];
      let searchFrom = 0;
      for (let sentenceIndex = 0; sentenceIndex < index; sentenceIndex += 1) {
        const priorText = detectedSentences[sentenceIndex]?.text?.trim();
        if (!priorText) continue;
        const priorPosition = sourceSnapshot.indexOf(priorText, searchFrom);
        if (priorPosition >= 0) searchFrom = priorPosition + priorText.length;
      }
      const position = sourceSnapshot.indexOf(original, searchFrom);
      if (position < 0) throw new Error('The highlighted sentence could not be located at its detected position. Run detection again.');
      const updated = sourceSnapshot.slice(0, position) + rewritten + sourceSnapshot.slice(position + original.length);
      setToolInput(updated);
      setSentenceRewrites((current) => ({
        ...current,
        [index]: { original, rewritten, loading: false, applied: true, previousText: sourceSnapshot },
      }));
      setUiNotice('Sentence rewrite inserted automatically. Rechecking the updated text…');
      try {
        await verifyEditedText(updated);
        setUiNotice('Rewrite inserted and the updated text has been rechecked.');
      } catch (error) {
        setUiNotice(error instanceof Error ? error.message : 'Rewrite inserted, but automatic rechecking failed.');
      }
    } catch (error) {
      setSentenceRewrites((current) => ({
        ...current,
        [index]: { original, rewritten: '', loading: false, error: error instanceof Error ? error.message : 'Unable to paraphrase this sentence.' },
      }));
    }
  };

  const undoSentenceRewrite = (index: number) => {
    const item = sentenceRewrites[index];
    if (!item?.applied || !item.previousText) return;
    setToolInput(item.previousText);
    setSentenceRewrites({});
    void verifyEditedText(item.previousText).catch((error) =>
      setUiNotice(error instanceof Error ? error.message : 'Undo completed, but rechecking failed.')
    );
    setUiNotice('Automatic insertion undone.');
  };

  const runHumanizeLoop = async () => {
    if (!toolInput.trim()) return;
    setToolLoading(true);
    setLastRewriteDelta(null);
    setUiNotice('');
    try {
      // Always measure the current text freshly so the "before" number is
      // accurate even if the user has not pressed Detect AI first.
      const beforeReport = await verifyEditedText(toolInput);
      const beforeAi = beforeReport.probabilities.ai_generated;

      const r = await fetch('/api/v1/coach', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: toolInput,
          max_attempts: 3,
          min_severity: 'medium',
          ...writerRequestFields,
        }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Python writing service failed.');
      const improvedText = data.final?.text;
      if (!improvedText) throw new Error('The humanizer did not return revised text.');
      const writer = data.writer || {};
      setToolInput(improvedText);

      // Re-detect the rewritten text and report how much AI remains.
      const report = await verifyEditedText(improvedText);
      const finalBlock = data.final || {};
      const semantic = finalBlock.semantic || null;
      const grammarBlock = finalBlock.grammar || null;
      setLastRewriteDelta({
        before: beforeAi,
        after: report.probabilities.ai_generated,
        beforeHuman: beforeReport.probabilities.likely_human,
        afterHuman: report.probabilities.likely_human,
        engine: (writer.engine as string) ?? null,
        model: (writer.model as string) ?? null,
        usedCloud: Boolean(writer.used_cloud_llm),
        semantic: semantic
          ? {
              available: Boolean(semantic.available),
              score: semantic.score == null ? null : Number(semantic.score),
              verdict: semantic.verdict ? String(semantic.verdict) : null,
            }
          : null,
        grammar: grammarBlock
          ? {
              available: Boolean(grammarBlock.available),
              issueCount: Number(grammarBlock.issue_count ?? 0) || 0,
            }
          : null,
        perplexity: {
          before:
            data.source?.perplexity?.perplexity == null
              ? null
              : Number(data.source.perplexity.perplexity),
          after:
            finalBlock.perplexity?.perplexity == null
              ? null
              : Number(finalBlock.perplexity.perplexity),
        },
      });
    } catch (error) {
      setUiNotice(error instanceof Error ? error.message : 'Humanize and review failed. Check that the Python API is running.');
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
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Writing analysis failed.');
      setAssistantResult(data);
    } catch (error) { setUiNotice(error instanceof Error ? error.message : 'Writing analysis failed.'); }
    finally {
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
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Grammar check failed.');
      setGrammarResult(data);
    } catch (error) { setUiNotice(error instanceof Error ? error.message : 'Grammar check failed.'); }
    finally {
      setToolLoading(false);
    }
  };

  const runPlagiarismCheck = async () => {
    if (!toolInput.trim() || !plagiarismSourceText.trim()) return;
    setToolLoading(true); setPlagiarismResult(null); setUiNotice('');
    try {
      const response = await fetch('/api/v1/plagiarism/check', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: toolInput, sources: [{ name: plagiarismSourceName || 'Reference source', text: plagiarismSourceText }] }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Originality comparison failed.');
      setPlagiarismResult(data);
    } catch (error) { setUiNotice(error instanceof Error ? error.message : 'Originality comparison failed.'); }
    finally { setToolLoading(false); }
  };

  const generateCitation = () => {
    const author = citationAuthor.trim(); const year = citationYear.trim(); const title = citationTitle.trim(); const publication = citationPublication.trim();
    if (!author || !year || !title || !publication) { setUiNotice(`Enter author, year, title and publication details to generate a ${citationStyle} reference.`); return; }
    const citation = makeReference(citationStyle, citationType, { author, year, title, publication, doi: citationDoi.trim() });
    setCitationResult(citation); setUiNotice(`${citationStyle}-style reference generated. Check the source details against your institution's guide.`);
  };

  const runTranslation = async () => {
    if (!toolInput.trim()) return;
    setTranslationLoading(true); setTranslationResult(''); setUiNotice('');
    try {
      const response = await fetch('/api/translate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: toolInput, targetLanguage: translationTarget, sourceLanguage: 'auto', model: ollamaStatus.activeModel }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || data.detail || 'Translation failed.');
      setTranslationResult(String(data.translatedText || ''));
      setUiNotice('Translation completed.');
    } catch (error) { setUiNotice(error instanceof Error ? error.message : 'Translation service is unavailable.'); }
    finally { setTranslationLoading(false); }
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
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Summarization failed.');
      setSummaryResult(data);
    } catch (error) { setUiNotice(error instanceof Error ? error.message : 'Summarization failed.'); }
    finally {
      setToolLoading(false);
    }
  };

  // Split the pasted text into plain and flagged runs so the backdrop can mark
  // exactly the sentences the detector flagged. Sentences are matched back to
  // their real document position (in order) so a highlight always lands on the
  // same characters the "rewrite" action would replace. Returns null when there
  // is nothing above the flag threshold, which keeps the textarea in plain mode.
  type EditorSegment = { text: string; score: number | null; index: number | null };
  const highlightSegments: EditorSegment[] | null = (() => {
    if (!aiResult || !toolInput) return null;
    const segments: EditorSegment[] = [];
    let cursor = 0;
    aiResult.sentences.forEach((sentence, index) => {
      const needle = (sentence.text || '').trim();
      if (!needle) return;
      const position = toolInput.indexOf(needle, cursor);
      if (position < 0) return;
      if (position > cursor) segments.push({ text: toolInput.slice(cursor, position), score: null, index: null });
      segments.push({ text: toolInput.slice(position, position + needle.length), score: sentence.aiProbability, index });
      cursor = position + needle.length;
    });
    if (cursor < toolInput.length) segments.push({ text: toolInput.slice(cursor), score: null, index: null });
    return segments.some((segment) => segment.index !== null && (segment.score ?? 0) >= 40) ? segments : null;
  })();
  const flaggedEditorSentences = (() => {
    if (!highlightSegments) return [];
    return aiResult
      ? aiResult.sentences
          .map((sentence, index) => ({ sentence, index }))
          .filter(({ sentence }) => sentence.aiProbability >= 40 && toolInput.includes(sentence.text.trim()))
      : [];
  })();

  // Keep the highlight backdrop aligned with the textarea: match its scroll
  // position and reserve the same width taken by a vertical scrollbar so the
  // wrap points stay identical between the two layers.
  useEffect(() => {
    const textarea = editorTextareaRef.current;
    const backdrop = editorBackdropRef.current;
    if (!textarea || !backdrop) return;
    const gutter = textarea.offsetWidth - textarea.clientWidth;
    backdrop.style.paddingRight = gutter > 0 ? `${gutter}px` : '0px';
    backdrop.scrollTop = textarea.scrollTop;
    backdrop.scrollLeft = textarea.scrollLeft;
  }, [toolInput, aiResult, highlightSegments]);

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
            title={`Writing model: ${activeWriterLabel}. Click to change.`}
            className="flex items-center gap-1.5 text-[11px] font-semibold px-3 py-1.5 rounded-full border border-[#FFF2BA]/40 bg-[#FFF2BA] text-[#0F3C65] hover:bg-[#F3E299] transition cursor-pointer max-w-[260px]"
          >
            <span className={`w-2 h-2 rounded-full ${writerPillDot}`} />
            <span className="truncate">{writerPillLabel}</span>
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
            onClick={() => setShowSettingsPanel(true)}
            className="p-2 text-[#FFF2BA] hover:text-white hover:bg-white/10 rounded-full transition cursor-pointer"
          >
            <Settings className="w-4 h-4" />
          </button>
          <button
            title="Account"
            onClick={() => setShowAccountPanel(true)}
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
          {uiNotice && <div role="status" aria-live="polite" className="max-w-6xl mx-auto mb-3 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700">{uiNotice}</div>}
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
                            if (t) {
                              setToolInput(t);
                              setAiResult(null);
                              setLastRewriteDelta(null);
                              setSentenceRewrites({});
                            }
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

                  <div className="relative flex-1 min-h-[300px]">
                    {highlightSegments && (
                      <div
                        ref={editorBackdropRef}
                        aria-hidden="true"
                        className="pointer-events-none absolute inset-0 overflow-hidden whitespace-pre-wrap break-words text-[15px] leading-relaxed text-[#1F2937]"
                      >
                        {highlightSegments.map((segment, segmentIndex) =>
                          segment.index === null ? (
                            <span key={segmentIndex}>{segment.text}</span>
                          ) : (
                            <mark
                              key={segmentIndex}
                              title={`Sentence ${segment.index + 1} · ${(segment.score ?? 0).toFixed(0)}% AI-like`}
                              className={`rounded px-0.5 ${
                                (segment.score ?? 0) >= 60
                                  ? 'bg-[#FECACA] text-[#7F1D1D]'
                                  : 'bg-[#FDE68A] text-[#7C2D12]'
                              }`}
                            >
                              {segment.text}
                            </mark>
                          )
                        )}
                      </div>
                    )}
                    <textarea
                      ref={editorTextareaRef}
                      value={toolInput}
                      onChange={(e) => {
                        setToolInput(e.target.value);
                        setAiResult(null);
                        setLastRewriteDelta(null);
                        setSentenceRewrites({});
                      }}
                      onScroll={() => {
                        if (editorBackdropRef.current && editorTextareaRef.current) {
                          editorBackdropRef.current.scrollTop = editorTextareaRef.current.scrollTop;
                          editorBackdropRef.current.scrollLeft = editorTextareaRef.current.scrollLeft;
                        }
                      }}
                      placeholder="Add at least 40 words to detect AI content..."
                      className={`relative w-full h-full min-h-[300px] resize-none border-0 focus:outline-none bg-transparent text-[15px] leading-relaxed caret-[#1F2937] placeholder:text-[#9CA3AF] ${
                        highlightSegments ? 'text-transparent' : 'text-[#1F2937]'
                      }`}
                    />
                  </div>

                  {highlightSegments && flaggedEditorSentences.length > 0 && (
                    <div className="mt-3 rounded-xl border border-[#FDE68A] bg-[#FFFBEB] p-3">
                      <div className="flex items-center gap-2 text-xs font-semibold text-[#92400E]">
                        <AlertTriangle className="w-3.5 h-3.5" />
                        {flaggedEditorSentences.length} AI-flagged section
                        {flaggedEditorSentences.length > 1 ? 's' : ''} highlighted in your text
                      </div>
                      <p className="mt-1 text-[11px] leading-relaxed text-[#92400E]/80">
                        Rewrite only these highlighted sentences — the rest of your text is left untouched and meaning is
                        preserved.
                      </p>
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {flaggedEditorSentences.map(({ sentence, index }) => {
                          const rewrite = sentenceRewrites[index];
                          return (
                            <button
                              key={index}
                              onClick={() => void paraphraseDetectedSentence(sentence, index)}
                              disabled={toolLoading || rewrite?.loading}
                              title={sentence.text}
                              className="inline-flex items-center gap-1 rounded-full bg-[#0F3C65] text-white px-3 py-1.5 text-[10px] font-semibold disabled:opacity-50 transition hover:bg-[#0B2E4E]"
                            >
                              <Wand2 className="w-3 h-3" />
                              {rewrite?.loading
                                ? `Rewriting S${index + 1}…`
                                : `Rewrite S${index + 1} (${sentence.aiProbability.toFixed(0)}%)`}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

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

                      {aiResult && (
                        <div className="mb-3 flex items-center gap-4 border-b border-[#E5E7EB]">
                          {([
                            ['overview', 'Overview'],
                            ['details', 'Details'],
                            ['evidence', 'Evidence'],
                          ] as const).map(([id, tabLabel]) => (
                            <button
                              key={id}
                              onClick={() => setDetectorTab(id)}
                              className={`-mb-px cursor-pointer border-b-2 px-1 pb-2 text-xs font-semibold transition ${
                                detectorTab === id
                                  ? 'border-[#0F3C65] text-[#0F3C65]'
                                  : 'border-transparent text-[#6B7280] hover:text-[#111827]'
                              }`}
                            >
                              {tabLabel}
                            </button>
                          ))}
                        </div>
                      )}

                      {aiResult && detectorTab === 'overview' && (
                        <div className="space-y-4">
                          <SemiGauge value={aiResult.aiScore} label="AI GPT" />
                          <div className="space-y-2">
                            <ProbabilityRow dotClass="bg-[#EF4444]" label="AI-generated" value={aiResult.probabilities.ai_generated} />
                            <ProbabilityRow dotClass="bg-[#F59E0B]" label="Mixed" value={aiResult.probabilities.ai_assisted_or_paraphrased} />
                            <ProbabilityRow dotClass="bg-[#22C55E]" label="Human-written" value={aiResult.probabilities.likely_human} />
                          </div>

                          <div className="rounded-xl border border-[#E5E7EB] p-3">
                            <div className="flex items-start gap-2">
                              <AlertTriangle
                                className={`mt-0.5 h-4 w-4 shrink-0 ${
                                  aiResult.aiScore >= 70 ? 'text-[#D9534F]' : aiResult.aiScore >= 45 ? 'text-[#F59E0B]' : 'text-[#22C55E]'
                                }`}
                              />
                              <div>
                                <div
                                  className={`text-sm font-bold ${
                                    aiResult.aiScore >= 70 ? 'text-[#B91C1C]' : aiResult.aiScore >= 45 ? 'text-[#B45309]' : 'text-[#15803D]'
                                  }`}
                                >
                                  {aiResult.verdict}
                                </div>
                                <p className="mt-0.5 text-[11px] text-[#6B7280]">
                                  {aiResult.triggers[0] || 'No notable signals detected.'}
                                </p>
                              </div>
                            </div>
                            <div className="mt-3 flex items-center justify-between rounded-lg bg-[#F8F9FA] px-3 py-2">
                              <div>
                                <div className="text-[11px] font-semibold text-[#111827]">Confidence: {aiResult.confidence}</div>
                                <div className="text-[10px] text-[#6B7280]">
                                  Score band {aiResult.lowerBound}–{aiResult.upperBound}% · {aiResult.wordCount} words
                                </div>
                              </div>
                              <button onClick={() => setDetectorTab('details')} className="cursor-pointer text-[11px] font-semibold text-[#0F3C65]">
                                Why this score →
                              </button>
                            </div>
                            <div className="mt-2 space-y-1.5">
                              {aiResult.calibration.active && aiResult.calibration.metrics ? (
                                <p className="text-[10px] leading-relaxed text-[#6B7280]">
                                  Calibrated on {Number(aiResult.calibration.metrics.examples ?? 0)} labelled
                                  examples
                                  {aiResult.calibration.metrics.roc_auc != null
                                    ? ` · ROC-AUC ${aiResult.calibration.metrics.roc_auc}`
                                    : ''}
                                  {aiResult.calibration.metrics.brier_calibrated != null
                                    ? ` · Brier ${aiResult.calibration.metrics.brier_calibrated}`
                                    : ''}
                                  . Percentages are fitted to measured labels, not asserted constants.
                                </p>
                              ) : (
                                <p className="text-[10px] leading-relaxed text-[#9CA3AF]">
                                  Uncalibrated heuristic estimate from the HAI-DX engine ({aiResult.modelVersion}).
                                  The percentages are not yet measured against labelled data - calibrate the
                                  detector to replace this with measured accuracy.
                                </p>
                              )}
                              {aiResult.benchmark && (
                                <div className="rounded-lg border border-[#E5E7EB] bg-white p-2">
                                  <div className="mb-1 flex items-center justify-between gap-2">
                                    <span className="text-[10px] font-bold uppercase tracking-wide text-[#6B7280]">
                                      Measured accuracy
                                    </span>
                                    <span className="shrink-0 text-[9px] text-[#9CA3AF]">
                                      {aiResult.benchmark.dataset}
                                      {aiResult.benchmark.samples ? ` · ${aiResult.benchmark.samples} samples` : ''}
                                    </span>
                                  </div>
                                  <div className="flex items-center gap-4 text-[10px] text-[#374151]">
                                    <span>
                                      <strong className="text-base text-[#0F3C65]">
                                        {aiResult.benchmark.accuracyPercent.toFixed(1)}%
                                      </strong>{' '}
                                      accuracy
                                    </span>
                                    <span>
                                      <strong className="text-base text-[#0F3C65]">
                                        {aiResult.benchmark.falsePositiveRate != null
                                          ? `${(aiResult.benchmark.falsePositiveRate * 100).toFixed(1)}%`
                                          : 'n/a'}
                                      </strong>{' '}
                                      false positives
                                    </span>
                                  </div>
                                  <p className="mt-1 text-[9px] text-[#9CA3AF]">
                                    Measured in internal testing, not a third-party certification.
                                  </p>
                                </div>
                              )}
                              {aiResult.transformer && (
                                <div className="rounded-lg border border-[#E5E7EB] bg-white p-2">
                                  <div className="mb-1 flex items-center justify-between gap-2">
                                    <span className="text-[10px] font-bold uppercase tracking-wide text-[#6B7280]">
                                      Transformer signal
                                    </span>
                                    <span className="shrink-0 text-[9px] text-[#9CA3AF]">
                                      {aiResult.transformer.ensemble
                                        ? `ensembled · weight ${aiResult.transformer.weight}`
                                        : 'not ensembled'}
                                    </span>
                                  </div>
                                  {aiResult.transformer.score != null ? (
                                    <div className="flex items-center gap-4 text-[10px] text-[#374151]">
                                      <span>
                                        <strong className="text-base text-[#0F3C65]">
                                          {aiResult.transformer.score.toFixed(1)}%
                                        </strong>{' '}
                                        AI-like
                                      </span>
                                      <span className="truncate text-[9px] text-[#9CA3AF]">
                                        {aiResult.transformer.model}
                                      </span>
                                    </div>
                                  ) : (
                                    <p className="text-[10px] leading-relaxed text-[#9CA3AF]">
                                      {aiResult.transformer.note || 'Transformer signal unavailable.'}
                                    </p>
                                  )}
                                </div>
                              )}
                              {aiResult.externalChecks.length > 0 ? (
                                <div className="rounded-lg border border-[#E5E7EB] bg-white p-2">
                                  <div className="mb-1 text-[10px] font-bold uppercase tracking-wide text-[#6B7280]">
                                    Independent detectors
                                  </div>
                                  <div className="space-y-1">
                                    {aiResult.externalChecks.map((check) => {
                                      const score = check.aiScore;
                                      const tone = !check.ok
                                        ? 'text-[#9CA3AF]'
                                        : score == null
                                          ? 'text-[#6B7280]'
                                          : score >= 70
                                            ? 'text-[#B91C1C]'
                                            : score >= 45
                                              ? 'text-[#B45309]'
                                              : 'text-[#15803D]';
                                      return (
                                        <div key={check.id} className="flex items-center justify-between gap-2 text-[10px]">
                                          <span className="truncate text-[#374151]">{check.label}</span>
                                          <span className={`shrink-0 font-semibold ${tone}`}>
                                            {check.ok && score != null
                                              ? `${score.toFixed(0)}% AI`
                                              : check.ok
                                                ? check.verdict || 'no score'
                                                : 'unavailable'}
                                          </span>
                                        </div>
                                      );
                                    })}
                                  </div>
                                </div>
                              ) : (
                                <p className="text-[10px] leading-relaxed text-[#9CA3AF]">
                                  No independent detectors configured. Install the local open-source model with
                                  {' '}
                                  <span className="font-mono">pip install 'humaniseai[hf]'</span> or add a detector
                                  API key to cross-check this score.
                                </p>
                              )}
                              {aiResult.perplexity && (
                                <div className="rounded-lg border border-[#E5E7EB] bg-white p-2">
                                  <div className="mb-1 text-[10px] font-bold uppercase tracking-wide text-[#6B7280]">
                                    Perplexity (measured)
                                  </div>
                                  <div className="flex items-center justify-between gap-2 text-[10px]">
                                    <span className="truncate text-[#374151]">
                                      {aiResult.perplexity.model}
                                    </span>
                                    <span className="shrink-0 font-semibold text-[#111827]">
                                      {aiResult.perplexity.perplexity != null
                                        ? aiResult.perplexity.perplexity.toFixed(1)
                                        : aiResult.perplexity.available
                                          ? 'n/a'
                                          : 'unavailable'}
                                      {aiResult.perplexity.band
                                        ? ` · ${aiResult.perplexity.band}`
                                        : ''}
                                    </span>
                                  </div>
                                  {aiResult.perplexity.note && (
                                    <p className="mt-1 text-[10px] text-[#9CA3AF]">
                                      {aiResult.perplexity.note}
                                    </p>
                                  )}
                                  {aiResult.perplexity.error && (
                                    <p className="mt-1 text-[10px] text-[#B45309]">
                                      {aiResult.perplexity.error}
                                    </p>
                                  )}
                                </div>
                              )}
                            </div>
                          </div>
                          {aiResult.detectorProjection && aiResult.detectorProjection.detectors.length > 0 && (
                            <div className="rounded-xl border border-[#E5E7EB] p-3">
                              <div className="mb-2 flex items-center justify-between gap-2">
                                <span className="text-[11px] font-bold text-[#0F3C65]">
                                  How 8 other detectors would likely score this
                                </span>
                                <span className="shrink-0 rounded-full bg-[#FFF2BA] px-2 py-0.5 text-[9px] font-bold uppercase tracking-wide text-[#8A6D1D]">
                                  Modelled
                                </span>
                              </div>
                              <div className="space-y-1.5">
                                {aiResult.detectorProjection.detectors.map((detector) => {
                                  const tone =
                                    detector.projected >= 70
                                      ? 'text-[#B91C1C]'
                                      : detector.projected >= 45
                                        ? 'text-[#B45309]'
                                        : 'text-[#15803D]';
                                  const DetectorIcon = DETECTOR_ICONS[detector.id] ?? ScanSearch;
                                  return (
                                    <div key={detector.id} className="flex items-center justify-between gap-2 text-[10px]">
                                      <div className="flex min-w-0 items-center gap-1.5">
                                        <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-[#F3F4F6] text-[#0F3C65]">
                                          <DetectorIcon className="h-3 w-3" />
                                        </span>
                                        <div className="min-w-0">
                                          <div className="truncate text-[#374151]">{detector.label}</div>
                                          <div className="truncate text-[9px] text-[#9CA3AF]">{detector.family}</div>
                                        </div>
                                      </div>
                                      <span className={`shrink-0 font-semibold ${tone}`}>
                                        {detector.projected.toFixed(0)}%
                                      </span>
                                    </div>
                                  );
                                })}
                              </div>
                              <p className="mt-2 text-[10px] leading-relaxed text-[#9CA3AF]">
                                {aiResult.detectorProjection.note}
                              </p>
                            </div>
                          )}
                        </div>
                      )}
                      {aiResult && detectorTab === 'details' && (
                        <div className="max-h-[430px] space-y-3 overflow-y-auto pr-1">
                          {aiResult.attribution && (
                            <div className="rounded-lg border border-[#E5E7EB] bg-[#F8F9FA] p-2.5">
                              <div className="mb-1 text-[11px] font-bold text-[#0F3C65]">
                                {aiResult.attribution.source === 'trained_classifier'
                                  ? 'Most likely generator (trained classifier)'
                                  : 'Possible writing style (weak indicator)'}
                              </div>
                              <p className="text-[11px] text-[#374151]">{aiResult.attribution.family}</p>
                              <p className="mt-1 text-[10px] text-[#6B7280]">Confidence: {aiResult.attribution.confidence}</p>
                              {aiResult.attribution.summary && (
                                <p className="mt-1 text-[10px] text-[#374151]">{aiResult.attribution.summary}</p>
                              )}
                              {aiResult.attribution.cues.length > 0 && (
                                <ul className="mt-1.5 space-y-0.5 text-[10px] text-[#6B7280]">
                                  {aiResult.attribution.cues.map((cue, i) => (
                                    <li key={i}>• {cue}</li>
                                  ))}
                                </ul>
                              )}
                              <p className="mt-1.5 text-[10px] italic text-[#9CA3AF]">{aiResult.attribution.note}</p>
                            </div>
                          )}

                          <div className="rounded-lg border border-[#E5E7EB] p-2.5">
                            <div className="mb-1.5 text-[11px] font-bold text-[#0F3C65]">Signal breakdown</div>
                            <div className="space-y-2">
                              {aiResult.signals.map((signal) => (
                                <div key={signal.key}>
                                  <div className="flex items-center justify-between text-[11px]">
                                    <span className="text-[#374151]">{signal.label}</span>
                                    <span className="font-semibold text-[#111827]">{Math.round(signal.value * 100)}%</span>
                                  </div>
                                  <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#E5E7EB]">
                                    <div className="h-full bg-[#0F3C65]" style={{ width: `${Math.round(signal.value * 100)}%` }} />
                                  </div>
                                  <p className="mt-0.5 text-[10px] text-[#6B7280]">{signal.detail}</p>
                                </div>
                              ))}
                            </div>
                          </div>

                          {aiResult.triggers.length > 0 && (
                            <div className="rounded-lg border border-[#F3E299] bg-[#FFF2BA]/60 p-2.5">
                              <div className="mb-1 text-[11px] font-bold text-[#0F3C65]">Trigger analysis</div>
                              <ul className="space-y-0.5 text-[11px] text-[#374151]">
                                {aiResult.triggers.map((trigger, i) => (
                                  <li key={i}>• {trigger}</li>
                                ))}
                              </ul>
                            </div>
                          )}

                          <div className="rounded-lg border border-[#E5E7EB] p-2.5">
                            <div className="mb-1 text-[11px] font-bold text-[#0F3C65]">Help improve the detector</div>
                            <p className="mb-2 text-[10px] text-[#6B7280]">
                              Save the correct label for this text. Verified examples can retrain the local classifier.
                            </p>
                            {feedbackState.message ? (
                              <p role="status" className="text-[10px] text-[#374151]">{feedbackState.message}</p>
                            ) : (
                              <div className="flex flex-wrap gap-1.5">
                                <button onClick={() => void submitFeedback('human')} disabled={feedbackState.busy} className="cursor-pointer rounded-full border border-[#22C55E] px-2.5 py-1 text-[10px] font-semibold text-[#15803D] disabled:opacity-50">A human wrote this</button>
                                <button onClick={() => void submitFeedback('mixed')} disabled={feedbackState.busy} className="cursor-pointer rounded-full border border-[#F59E0B] px-2.5 py-1 text-[10px] font-semibold text-[#B45309] disabled:opacity-50">AI-edited</button>
                                <button onClick={() => void submitFeedback('ai')} disabled={feedbackState.busy} className="cursor-pointer rounded-full border border-[#EF4444] px-2.5 py-1 text-[10px] font-semibold text-[#B91C1C] disabled:opacity-50">AI-generated</button>
                              </div>
                            )}
                            <div className="mt-2.5 flex items-center justify-between gap-2 border-t border-[#E5E7EB] pt-2">
                              <span className="text-[10px] text-[#6B7280]">
                                {feedbackStats ? `${feedbackStats.counts.ai} AI · ${feedbackStats.counts.human} human saved` : 'No feedback saved yet'}
                              </span>
                              <button
                                onClick={() => void retrainFromFeedback()}
                                disabled={feedbackState.busy || !feedbackStats?.trainable}
                                title={feedbackStats?.trainable ? 'Retrain the detector from saved feedback' : 'Need at least 10 AI and 10 human examples'}
                                className="cursor-pointer rounded-full bg-[#0F3C65] px-3 py-1 text-[10px] font-semibold text-white disabled:opacity-40"
                              >
                                Retrain detector
                              </button>
                            </div>
                          </div>
                        </div>
                      )}

                      {aiResult && detectorTab === 'evidence' && (
                        <div className="max-h-[430px] space-y-3 overflow-y-auto pr-1">
                          {aiResult.flaggedPhrases.length > 0 && (
                            <div className="p-2.5 rounded-lg bg-[#FEF2F2] border border-[#FECACA]">
                              <div className="text-[11px] font-bold text-[#991B1B] mb-1.5">
                                Top indicators driving the score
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

                          {aiResult.flags.length > 0 && (
                            <div className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] p-2.5">
                              <div className="mb-1.5 text-[11px] font-bold text-[#991B1B]">
                                Flagged passages (each names its signal)
                              </div>
                              <ul className="space-y-2">
                                {aiResult.flags.map((flag) => (
                                  <li key={flag.index}>
                                    <p className="text-[11px] italic leading-relaxed text-[#374151]">
                                      &ldquo;{flag.quote}&rdquo;
                                    </p>
                                    <p className="mt-0.5 text-[10px] text-[#6B7280]">
                                      <span className="font-semibold uppercase text-[#B91C1C]">{flag.label}</span>
                                      {' · score '}
                                      {flag.score.toFixed(0)}
                                      {flag.signals.length > 0
                                        ? ` · signal: ${flag.signals.join(', ')}`
                                        : ' · no single dominant signal'}
                                    </p>
                                  </li>
                                ))}
                              </ul>
                            </div>
                          )}

                          {aiResult.challenge.length > 0 && (
                            <div className="rounded-lg border border-[#E5E7EB] bg-[#F8F9FA] p-2.5">
                              <div className="mb-1.5 text-[11px] font-bold text-[#0F3C65]">
                                Challenge a false positive
                              </div>
                              <div className="space-y-2">
                                {aiResult.challenge.map((point) => (
                                  <div key={point.signal}>
                                    <div className="flex items-center justify-between text-[11px]">
                                      <span className="text-[#374151]">{point.label}</span>
                                      <span
                                        className={`font-semibold ${
                                          point.direction === 'ai'
                                            ? 'text-[#B91C1C]'
                                            : point.direction === 'human'
                                              ? 'text-[#15803D]'
                                              : 'text-[#B45309]'
                                        }`}
                                      >
                                        {Math.round(point.value * 100)}%
                                      </span>
                                    </div>
                                    <p className="mt-0.5 text-[10px] leading-relaxed text-[#6B7280]">{point.note}</p>
                                  </div>
                                ))}
                              </div>
                              <p className="mt-1.5 text-[10px] italic text-[#9CA3AF]">
                                Each note compares your own figure for that signal with typical human and AI
                                writing. Edit the passage to change the named signal.
                              </p>
                            </div>
                          )}

                          {aiResult.sentences.map((s, idx) => {
                            const rewrite = sentenceRewrites[idx];
                            const flagged = s.aiProbability >= 40;
                            return (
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
                                <div className="flex items-start gap-2">
                                  <span className="text-[10px] font-bold text-[#6B7280] pt-0.5">S{idx + 1}</span>
                                  <p className="text-[#1F2937] flex-1 leading-relaxed">{flagged ? <mark className="rounded px-0.5 bg-[#FDE68A] text-[#1F2937]">{s.text}</mark> : s.text}</p>
                                </div>
                                <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-[#6B7280]">
                                  <span>{s.reason}</span>
                                  <span className="font-semibold">{s.aiProbability}% AI-like</span>
                                </div>
                                {flagged && (
                                  <div className="mt-2 flex flex-wrap items-center gap-1.5"><span className="text-[10px] text-[#6B7280]">Highlighted sentence · rewrite replaces this exact position</span>
                                    <button
                                      onClick={() => void paraphraseDetectedSentence(s, idx)}
                                      disabled={toolLoading || rewrite?.loading}
                                      className="rounded-full bg-[#0F3C65] text-white px-3 py-1.5 text-[10px] font-semibold disabled:opacity-50"
                                    >
                                      {rewrite?.loading ? 'Rewriting…' : 'Rewrite & insert here'}
                                    </button>

                                  </div>
                                )}
                                {rewrite?.error && <p role="alert" className="mt-2 text-[11px] text-red-700">{rewrite.error}</p>}
                                {rewrite?.rewritten && (
                                  <div className="mt-2 rounded-lg border border-emerald-200 bg-white p-2.5 space-y-2">
                                    <div className="flex items-center justify-between gap-2">
                                      <div className="text-[10px] font-bold uppercase tracking-wide text-emerald-700">
                                        {rewrite.applied ? 'Automatically inserted' : 'Rewritten sentence'}
                                      </div>
                                      <button onClick={() => void copyText(rewrite.rewritten)} className="inline-flex items-center gap-1 rounded-full border border-slate-300 px-2.5 py-1 text-[10px] font-semibold text-slate-700">
                                        <Copy className="w-3 h-3" /> Copy
                                      </button>
                                    </div>
                                    <p className="text-xs text-[#374151]">{rewrite.rewritten}</p>
                                    {rewrite.applied && (
                                      <div className="flex justify-end">
                                        <button onClick={() => undoSentenceRewrite(idx)} className="rounded-full border border-slate-300 px-3 py-1.5 text-[10px] font-semibold text-slate-700">
                                          Undo insertion
                                        </button>
                                      </div>
                                    )}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>

                    <div className="bg-[#F8F9FA] border border-[#E5E7EB] rounded-xl p-3 text-center space-y-2">
                      {aiResult ? (
                        <>
                          {lastRewriteDelta && (
                            <div className="rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-2 text-left">
                              <div className="text-[10px] font-semibold uppercase tracking-wide text-[#6B7280]">
                                Humanise result (this detector)
                              </div>
                              <div className="mt-1 flex items-center gap-2 text-xs text-[#111827]">
                                <span className="font-semibold">{lastRewriteDelta.before.toFixed(0)}% AI-generated</span>
                                <ChevronRight className="h-3 w-3 text-[#6B7280]" />
                                <span className="font-semibold text-[#0F3C65]">{lastRewriteDelta.after.toFixed(0)}% AI-generated</span>
                                <span className={`ml-auto font-semibold ${lastRewriteDelta.after <= lastRewriteDelta.before ? 'text-emerald-600' : 'text-[#D9534F]'}`}>
                                  {lastRewriteDelta.after <= lastRewriteDelta.before ? '▼' : '▲'} {Math.abs(lastRewriteDelta.after - lastRewriteDelta.before).toFixed(1)} pts
                                </span>
                              </div>
                              <div className="mt-1 flex items-center gap-1.5 text-sm font-bold text-emerald-600">
                                <CheckCircle2 className="h-4 w-4" />
                                Now {(100 - lastRewriteDelta.after).toFixed(0)}% not flagged as AI-generated
                              </div>
                              <div className="mt-0.5 flex items-center gap-1.5 text-[11px] font-semibold text-emerald-700">
                                <CheckCircle2 className="h-3.5 w-3.5" />
                                {lastRewriteDelta.afterHuman.toFixed(0)}% reads as human-written
                                {lastRewriteDelta.after <= 20 ? ' · no meaningful AI patterns remain' : ''}
                              </div>
                              {lastRewriteDelta.after <= 20 && (
                                <div className="mt-0.5 text-[11px] text-emerald-700">
                                  This detector sees essentially no AI-generated patterns in the rewrite.
                                </div>
                              )}
                              <div className="mt-1 truncate text-[10px] text-[#6B7280]">
                                Rewritten with {describeWriterUsed(lastRewriteDelta.engine, lastRewriteDelta.model, lastRewriteDelta.usedCloud)}
                              </div>
                              {(lastRewriteDelta.semantic?.available ||
                                lastRewriteDelta.grammar?.available ||
                                lastRewriteDelta.perplexity?.after != null) && (
                                <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[10px] text-[#6B7280]">
                                  {lastRewriteDelta.semantic?.available && lastRewriteDelta.semantic.score != null && (
                                    <span>
                                      Meaning: {lastRewriteDelta.semantic.score.toFixed(0)}%
                                      {lastRewriteDelta.semantic.verdict ? ` (${lastRewriteDelta.semantic.verdict})` : ''}
                                    </span>
                                  )}
                                  {lastRewriteDelta.grammar?.available && (
                                    <span>
                                      Grammar: {lastRewriteDelta.grammar.issueCount} issue
                                      {lastRewriteDelta.grammar.issueCount === 1 ? '' : 's'}
                                    </span>
                                  )}
                                  {lastRewriteDelta.perplexity?.after != null && (
                                    <span>
                                      Perplexity: {lastRewriteDelta.perplexity.after.toFixed(1)}
                                      {lastRewriteDelta.perplexity.before != null
                                        ? ` (from ${lastRewriteDelta.perplexity.before.toFixed(1)})`
                                        : ''}
                                    </span>
                                  )}
                                </div>
                              )}
                              <div className="mt-0.5 text-[10px] text-[#6B7280]">
                                {(() => {
                                  const cal = aiResult.calibration;
                                  const calLabel = cal.active
                                    ? `HAI-DX (calibrated${cal.metrics?.roc_auc != null ? `, ROC-AUC ${cal.metrics.roc_auc}` : ''})`
                                    : 'HAI-DX (uncalibrated heuristic)';
                                  const ok = aiResult.externalChecks.filter(
                                    (check) => check.ok && check.aiScore != null
                                  );
                                  if (ok.length > 0) {
                                    const scores = ok.map((check) => check.aiScore as number);
                                    const lo = Math.min(...scores).toFixed(0);
                                    const hi = Math.max(...scores).toFixed(0);
                                    return `Measured by ${calLabel} plus ${ok.length} independent detector${ok.length > 1 ? 's' : ''} (${lo}-${hi}% AI).`;
                                  }
                                  return `Measured by ${calLabel}. No independent detectors configured to cross-check this number.`;
                                })()}
                              </div>
                            </div>
                          )}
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
          ) : activeTool === 'Humanizer Flow' ? (
            <div className="max-w-5xl mx-auto space-y-4"><div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-3"><h2 className="font-bold text-lg">Humanizer Flow</h2><p className="text-xs text-slate-600">Rewrite, audit the result and review the changes. This workflow does not promise to bypass AI detectors.</p><textarea value={toolInput} onChange={(e) => setToolInput(e.target.value)} placeholder="Paste your draft..." className="w-full min-h-[220px] border rounded-xl p-3 text-sm" /><div className="flex justify-end"><button onClick={runHumanizeLoop} disabled={!toolInput.trim() || toolLoading} className="bg-[#0F3C65] text-white rounded-full px-6 py-2 text-sm disabled:opacity-50">{toolLoading ? 'Rewriting and checking…' : 'Humanize and review'}</button></div></div></div>
          ) : activeTool === 'Plagiarism Checker' ? (
            <div className="max-w-5xl mx-auto space-y-4"><div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-3"><h2 className="font-bold text-lg">Plagiarism / source-overlap checker</h2><p className="text-xs text-slate-600">Compares your draft only with the reference text you provide. It does not search the internet or certify originality.</p><textarea value={toolInput} onChange={(e) => setToolInput(e.target.value)} placeholder="Paste your document..." className="w-full min-h-[150px] border rounded-xl p-3 text-sm" /><input value={plagiarismSourceName} onChange={(e) => setPlagiarismSourceName(e.target.value)} placeholder="Reference source name" className="w-full border rounded-lg p-2 text-sm" /><textarea value={plagiarismSourceText} onChange={(e) => setPlagiarismSourceText(e.target.value)} placeholder="Paste the comparison source..." className="w-full min-h-[130px] border rounded-xl p-3 text-sm" /><div className="flex justify-end"><button onClick={runPlagiarismCheck} disabled={!toolInput.trim() || !plagiarismSourceText.trim() || toolLoading} className="bg-[#0F3C65] text-white rounded-full px-6 py-2 text-sm disabled:opacity-50">{toolLoading ? 'Comparing…' : 'Compare sources'}</button></div></div>{plagiarismResult && <div className="bg-white border rounded-2xl p-5 space-y-2"><div className="font-semibold">Similarity: {plagiarismResult.overall_similarity}% ({plagiarismResult.level})</div><p className="text-xs text-slate-600">{plagiarismResult.scope}</p>{plagiarismResult.matches?.map((match: any, i: number) => <div key={i} className="border-t pt-2 text-sm"><b>{match.source}</b> · {match.similarity}% · {match.matched_words} matched words<p className="text-xs text-slate-600">{match.excerpt_text}</p></div>)}</div>}</div>
          ) : activeTool === 'Citation Generator' ? (
            <div className="max-w-3xl mx-auto bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-3"><h2 className="font-bold text-lg">Citation generator</h2><p className="text-xs text-slate-600">Creates a formatted draft reference (Harvard by default) from the details you supply. It does not discover or verify publication records.</p><div className="grid grid-cols-1 sm:grid-cols-2 gap-3"><label className="text-xs font-semibold">Citation style<select value={citationStyle} onChange={(e) => setCitationStyle(e.target.value)} className="mt-1 w-full border rounded-lg p-2 text-sm bg-white">{REFERENCE_STYLES.map((x) => <option key={x} value={x}>{x}</option>)}</select></label><label className="text-xs font-semibold">Source type<select value={citationType} onChange={(e) => setCitationType(e.target.value)} className="mt-1 w-full border rounded-lg p-2 text-sm bg-white">{REFERENCE_TYPES.map((x) => <option key={x} value={x}>{x}</option>)}</select></label></div><input value={citationAuthor} onChange={(e) => setCitationAuthor(e.target.value)} placeholder="Author / organisation (e.g. Smith, J.)" className="w-full border rounded-lg p-2 text-sm" /><input value={citationYear} onChange={(e) => setCitationYear(e.target.value)} placeholder="Year" className="w-full border rounded-lg p-2 text-sm" /><input value={citationTitle} onChange={(e) => setCitationTitle(e.target.value)} placeholder="Title of work" className="w-full border rounded-lg p-2 text-sm" /><input value={citationPublication} onChange={(e) => setCitationPublication(e.target.value)} placeholder="Journal, publisher or website details" className="w-full border rounded-lg p-2 text-sm" /><input value={citationDoi} onChange={(e) => setCitationDoi(e.target.value)} placeholder="DOI (optional)" className="w-full border rounded-lg p-2 text-sm" /><button onClick={generateCitation} className="bg-[#0F3C65] text-white rounded-full px-5 py-2 text-sm">Generate {citationStyle} reference</button>{citationResult && <div className="border rounded-xl p-3 text-sm"><p>{citationResult}</p><button onClick={() => void copyText(citationResult)} className="mt-2 text-xs font-semibold text-[#0F3C65]">Copy reference</button></div>}</div>
          ) : activeTool === 'Translator' ? (
            <div className="max-w-5xl mx-auto space-y-4">
              <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-3">
                <h2 className="font-bold text-lg text-[#111827] flex items-center gap-2"><Languages className="w-5 h-5 text-[#0F3C65]" /> Translator</h2>
                <p className="text-xs text-[#6B7280]">Translate using the configured local Ollama model. Meaning, names, numbers, citations and paragraph breaks are preserved where possible.</p>
                <div className="flex items-center gap-2"><label htmlFor="translation-target" className="text-xs font-semibold">Translate into</label><select id="translation-target" value={translationTarget} onChange={(e) => setTranslationTarget(e.target.value)} className="border border-[#D1D5DB] rounded-lg px-3 py-2 text-sm bg-white">{['English','French','Spanish','German','Portuguese','Italian','Dutch','Arabic','Chinese (Simplified)','Japanese','Korean','Hindi','Swahili','Twi'].map((lang) => <option key={lang} value={lang}>{lang}</option>)}</select></div>
                <textarea value={toolInput} onChange={(e) => { setToolInput(e.target.value); setTranslationResult(''); }} placeholder="Enter text to translate..." className="w-full min-h-[190px] border border-[#E5E7EB] rounded-xl p-3 text-sm" />
                <div className="flex justify-end"><button onClick={runTranslation} disabled={!toolInput.trim() || translationLoading} className="bg-[#0F3C65] hover:bg-[#0B2E4E] disabled:opacity-50 text-white text-sm font-semibold px-6 py-2 rounded-full">{translationLoading ? 'Translating…' : 'Translate'}</button></div>
              </div>
              {translationResult && <div className="bg-white border border-[#E0E4E8] rounded-2xl p-5 shadow-sm space-y-3"><div className="flex justify-between items-center"><h3 className="font-semibold text-sm">Translation</h3><button onClick={() => void copyText(translationResult)} className="text-xs font-semibold text-[#0F3C65]">Copy translation</button></div><textarea readOnly value={translationResult} className="w-full min-h-[190px] border border-[#E5E7EB] rounded-xl p-3 text-sm" /></div>}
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
          ) : activeTool === 'Academic Studio' ? (
            <AcademicWorkspace />
          ) : activeTool === 'Operations' ? (
            <OperationsConsole />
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
                          accept=".doc,.docx,.pdf,.txt,.md"
                          onChange={handleFileUpload}
                          className="hidden"
                        />
                        <button
                          onClick={() => fileInputRef.current?.click()}
                          disabled={isReadingFile}
                          title="Upload a Word (.doc, .docx), PDF, .txt or .md file"
                          className="flex items-center gap-1 text-xs font-medium text-[#4B5563] hover:text-[#111827] px-2.5 py-1.5 rounded-md hover:bg-[#F3F4F6] transition cursor-pointer disabled:opacity-50 disabled:cursor-wait"
                        >
                          <Upload className="w-3.5 h-3.5" />
                          <span className="hidden sm:inline">{isReadingFile ? 'Reading…' : 'Upload Doc'}</span>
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
      {showSettingsPanel && <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4" onClick={() => setShowSettingsPanel(false)}><div role="dialog" aria-modal="true" className="bg-white rounded-2xl max-w-md w-full p-5 space-y-3" onClick={(e) => e.stopPropagation()}><div className="flex justify-between items-center"><h3 className="font-bold">Writing settings</h3><button onClick={() => setShowSettingsPanel(false)} aria-label="Close settings"><X className="w-5 h-5" /></button></div><p className="text-sm text-slate-600">Language convention: {language}. Frozen terms: {frozenWords.length}.</p><label className="text-xs font-semibold">English convention</label><select value={language} onChange={(e) => setLanguage(e.target.value)} className="w-full border rounded-lg p-2 text-sm">{LANGUAGES.map((x) => <option key={x}>{x}</option>)}</select><label className="text-xs font-semibold">Rewrite intensity: {synonymLevel}/4</label><input type="range" min="1" max="4" value={synonymLevel} onChange={(e) => setSynonymLevel(Number(e.target.value))} className="w-full" /><button onClick={() => setShowSettingsPanel(false)} className="bg-[#0F3C65] text-white rounded-full px-4 py-2 text-sm">Save settings</button></div></div>}
      {showAccountPanel && <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4" onClick={() => setShowAccountPanel(false)}><div role="dialog" aria-modal="true" className="bg-white rounded-2xl max-w-md w-full p-5 space-y-3" onClick={(e) => e.stopPropagation()}><div className="flex justify-between items-center"><h3 className="font-bold">Workspace status</h3><button onClick={() => setShowAccountPanel(false)} aria-label="Close workspace status"><X className="w-5 h-5" /></button></div><p className="text-sm text-slate-600">Local workspace; account sign-in is not configured in this build.</p><p className="text-sm">Writing engine: {ollamaStatus.connected ? `Ollama (${ollamaStatus.activeModel})` : 'Deterministic local engine'}</p><p className="text-sm">Dataset entries: {datasetEntries.length}</p><button onClick={() => { setShowAccountPanel(false); loadDataset(); setShowModelModal(true); }} className="bg-[#0F3C65] text-white rounded-full px-4 py-2 text-sm">Open model and dataset tools</button></div></div>}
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
                  <div className="text-sm font-bold text-[#0F3C65]">{activeWriterLabel}</div>
                </div>
                <span
                  className={`px-2.5 py-1 rounded-full text-xs font-semibold ${
                    writerSelection.kind === 'engine' ? 'bg-[#0F3C65] text-[#FFF2BA]' : 'bg-emerald-600 text-white'
                  }`}
                >
                  {writerSelection.kind === 'engine' ? 'Local Mode' : writerSelection.kind === 'cloud' ? 'Cloud (third-party)' : writerSelection.kind === 'crew' ? 'CrewAI' : 'Local LLM'}
                </span>
              </div>

              <div className="space-y-3">
                <div className="text-sm font-bold text-[#0F3C65]">Model Selection</div>
                <div className="space-y-2">
                  <button
                    type="button"
                    onClick={() => {
                      writerChosenRef.current = true;
                      setCloudCustom(false);
                      setCloudModelOverride('');
                      setWriterSelection({ kind: 'engine' });
                    }}
                    className={`w-full text-left p-3 rounded-xl border flex items-center justify-between transition cursor-pointer ${
                      writerSelection.kind === 'engine'
                        ? 'border-[#0F3C65] bg-[#EFF6FF]'
                        : 'border-[#E5E7EB] bg-white hover:bg-[#F8F9FA]'
                    }`}
                  >
                    <div>
                      <div className="text-sm font-semibold text-[#0F3C65]">Local Humanizer Engine</div>
                      <div className="text-xs text-[#6B7280]">
                        Deterministic spelling and rewriting. Runs entirely on this machine.
                      </div>
                    </div>
                    <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-600 text-white">Ready</span>
                  </button>

                  {(() => {
                    const crew = modelsStatus?.crew_llm;
                    const selected = writerSelection.kind === 'crew';
                    const installed = Boolean(crew?.installed);
                    const ready = Boolean(crew?.available);
                    return (
                      <button
                        type="button"
                        disabled={!ready}
                        onClick={() => {
                          writerChosenRef.current = true;
                          setCloudCustom(false);
                          setCloudModelOverride('');
                          setWriterSelection({ kind: 'crew', model: crew?.default_model || '' });
                        }}
                        className={`w-full text-left p-3 rounded-xl border flex items-start justify-between transition ${
                          !ready
                            ? 'border-[#E5E7EB] bg-[#F8F9FA] opacity-70 cursor-not-allowed'
                            : selected
                              ? 'border-[#0F3C65] bg-[#EFF6FF] cursor-pointer'
                              : 'border-[#E5E7EB] bg-white hover:bg-[#F8F9FA] cursor-pointer'
                        }`}
                      >
                        <div>
                          <div className="text-sm font-semibold text-[#0F3C65] flex items-center gap-2">
                            CrewAI Multi-Agent
                            <span className="px-1.5 py-0.5 rounded-full text-[10px] font-semibold bg-[#EFF6FF] text-[#1D4ED8] border border-[#BFDBFE]">
                              Local · optional
                            </span>
                          </div>
                          <div className="text-xs text-[#6B7280]">
                            Two agents (editor + reviewer) collaborate on the rewrite using your local model.
                          </div>
                          {!installed && (
                            <div className="text-xs text-[#6B7280] mt-0.5">
                              Install with pip install 'humaniseai[agents]'
                            </div>
                          )}
                          {installed && !ready && (
                            <div className="text-xs text-[#6B7280] mt-0.5">Ollama is not running.</div>
                          )}
                        </div>
                        <span
                          className={`px-2.5 py-1 rounded-full text-xs font-semibold whitespace-nowrap ${
                            ready ? 'bg-emerald-600 text-white' : 'bg-[#E5E7EB] text-[#6B7280]'
                          }`}
                        >
                          {ready ? 'Ready' : installed ? 'Ollama offline' : 'Not installed'}
                        </span>
                      </button>
                    );
                  })()}

                  {(modelsStatus?.local_llm.models ?? []).map((model) => (
                    <button
                      key={`local-${model}`}
                      type="button"
                      onClick={() => {
                        writerChosenRef.current = true;
                        setCloudCustom(false);
                        setCloudModelOverride('');
                        setWriterSelection({ kind: 'local', model });
                      }}
                      className={`w-full text-left p-3 rounded-xl border flex items-center justify-between transition cursor-pointer ${
                        writerSelection.kind === 'local' && writerSelection.model === model
                          ? 'border-[#0F3C65] bg-[#EFF6FF]'
                          : 'border-[#E5E7EB] bg-white hover:bg-[#F8F9FA]'
                      }`}
                    >
                      <div>
                        <div className="text-sm font-semibold text-[#0F3C65]">{model}</div>
                        <div className="text-xs text-[#6B7280]">Local Ollama model. Text stays on this machine.</div>
                      </div>
                      <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-600 text-white">Ready</span>
                    </button>
                  ))}

                  {(modelsStatus?.cloud_llm.providers ?? []).map((provider) => {
                    const disabled = !provider.configured;
                    const selected = writerSelection.kind === 'cloud' && writerSelection.provider === provider.id;
                    const chosenModel =
                      (writerSelection.kind === 'cloud' ? writerSelection.model : '') || provider.default_model;
                    return (
                      <div key={`cloud-${provider.id}`} className="space-y-2">
                        <button
                          type="button"
                          disabled={disabled}
                          onClick={() => {
                            writerChosenRef.current = true;
                            setCloudCustom(false);
                            setCloudModelOverride('');
                            setWriterSelection({ kind: 'cloud', provider: provider.id, model: provider.default_model });
                          }}
                          className={`w-full text-left p-3 rounded-xl border flex items-start justify-between transition ${
                            disabled
                              ? 'border-[#E5E7EB] bg-[#F8F9FA] opacity-70 cursor-not-allowed'
                              : selected
                                ? 'border-[#0F3C65] bg-[#EFF6FF] cursor-pointer'
                                : 'border-[#E5E7EB] bg-white hover:bg-[#F8F9FA] cursor-pointer'
                          }`}
                        >
                          <div>
                            <div className="text-sm font-semibold text-[#0F3C65] flex items-center gap-2">
                              {provider.label}
                              <span className="px-1.5 py-0.5 rounded-full text-[10px] font-semibold bg-[#EFF6FF] text-[#1D4ED8] border border-[#BFDBFE]">
                                Third-party API
                              </span>
                            </div>
                            <div className="text-xs text-[#6B7280]">{provider.default_model}</div>
                            {provider.note && <div className="text-xs text-[#9CA3AF] mt-0.5">{provider.note}</div>}
                            {disabled && (
                              <div className="text-xs text-[#6B7280] mt-0.5">
                                Set {provider.api_key_env} in .env to enable
                              </div>
                            )}
                          </div>
                          <span
                            className={`px-2.5 py-1 rounded-full text-xs font-semibold whitespace-nowrap ${
                              disabled ? 'bg-[#E5E7EB] text-[#6B7280]' : 'bg-emerald-600 text-white'
                            }`}
                          >
                            {disabled ? 'Not configured' : 'Ready'}
                          </span>
                        </button>
                        {!disabled && (
                          <div className="flex flex-wrap items-center gap-2">
                            <button
                              type="button"
                              onClick={() => void testProviderConnection(provider.id, cloudModelOverride.trim() || chosenModel)}
                              disabled={providerTest[provider.id]?.loading}
                              className="text-xs font-semibold text-[#0F3C65] underline disabled:opacity-50"
                            >
                              {providerTest[provider.id]?.loading ? 'Testing…' : 'Test connection'}
                            </button>
                            {providerTest[provider.id]?.message && (
                              <span className={`text-xs ${providerTest[provider.id]?.ok ? 'text-emerald-700' : 'text-red-700'}`}>
                                {providerTest[provider.id]?.message}
                              </span>
                            )}
                          </div>
                        )}
                        {selected && (
                          <div className="space-y-2">
                            <label className="block text-xs font-semibold text-[#6B7280]">
                              Model
                              <select
                                value={cloudCustom ? '__custom__' : chosenModel}
                                onChange={(e) => {
                                  const value = e.target.value;
                                  if (value === '__custom__') {
                                    setCloudCustom(true);
                                    setCloudModelOverride('');
                                  } else {
                                    setCloudCustom(false);
                                    setCloudModelOverride('');
                                    setWriterSelection({ kind: 'cloud', provider: provider.id, model: value });
                                  }
                                }}
                                className="mt-1 w-full border border-[#D1D5DB] rounded-lg p-2.5 text-xs focus:outline-none focus:border-[#0F3C65]"
                              >
                                {provider.models.map((modelId) => (
                                  <option key={modelId} value={modelId}>
                                    {modelId}
                                    {modelId === provider.default_model ? ' (default)' : ''}
                                  </option>
                                ))}
                                <option value="__custom__">Custom model id…</option>
                              </select>
                            </label>
                            {cloudCustom && (
                              <input
                                type="text"
                                value={cloudModelOverride}
                                onChange={(e) => setCloudModelOverride(e.target.value)}
                                placeholder={`Enter any model id (e.g. ${provider.default_model})`}
                                className="w-full border border-[#D1D5DB] rounded-lg p-2.5 text-xs focus:outline-none focus:border-[#0F3C65]"
                              />
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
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
              <TrainingWorkbench />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
