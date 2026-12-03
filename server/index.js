import express from 'express';
import fs from 'fs';
import path from 'path';

const app = express();
const PORT = Number(process.env.PORT || 3001);
const FASTAPI_URL = (process.env.FASTAPI_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const DIST_PATH = path.join(process.cwd(), 'dist');
const DATASET_PATH = path.join(process.cwd(), 'server', 'dataset.json');
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://127.0.0.1:11434/api/generate';
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || 'llama3.2';

app.use(express.json({ limit: '25mb', verify: (req, _res, buffer) => { req.rawBody = Buffer.from(buffer); } }));

// React is the primary UI. Express forwards Python API routes to FastAPI.
app.use('/api/v1', async (req, res) => {
  try {
    const target = new URL(req.originalUrl, FASTAPI_URL);
    const headers = { ...req.headers };
    delete headers.host;
    delete headers.connection;
    delete headers['content-length'];
    const options = { method: req.method, headers };
    if (!['GET', 'HEAD'].includes(req.method)) {
      if (req.rawBody) {
        options.body = req.rawBody;
      } else {
        options.body = req;
        options.duplex = 'half';
        delete options.headers['content-length'];
      }
    }
    const upstream = await fetch(target, options);
    res.status(upstream.status);
    for (const name of ['content-type', 'content-disposition', 'cache-control']) {
      const value = upstream.headers.get(name);
      if (value) res.setHeader(name, value);
    }
    if (req.method === 'HEAD' || upstream.status === 204) return res.end();
    return res.send(Buffer.from(await upstream.arrayBuffer()));
  } catch (error) {
    return res.status(502).json({ detail: 'FastAPI backend is unavailable. Start it on port 8000.', error: error.message });
  }
});

app.get('/api/backend-health', async (_req, res) => {
  try {
    const response = await fetch(FASTAPI_URL + '/api/v1/health', { signal: AbortSignal.timeout(2500) });
    return res.status(response.status).json(await response.json());
  } catch {
    return res.status(503).json({ status: 'unavailable', backend: 'FastAPI' });
  }
});

const SYNONYMS = {
  important: ['crucial', 'essential', 'significant', 'vital', 'key'],
  use: ['utilize', 'employ', 'apply', 'leverage', 'operate'],
  utilize: ['use', 'employ', 'apply', 'leverage'],
  make: ['create', 'produce', 'generate', 'build', 'craft'],
  create: ['develop', 'produce', 'design', 'generate', 'form'],
  show: ['demonstrate', 'illustrate', 'reveal', 'indicate', 'display'],
  demonstrate: ['show', 'prove', 'illustrate', 'reveal'],
  help: ['assist', 'support', 'aid', 'facilitate', 'guide'],
  assist: ['help', 'support', 'aid', 'facilitate'],
  big: ['large', 'substantial', 'massive', 'considerable', 'major'],
  small: ['compact', 'minor', 'modest', 'tiny', 'minimal'],
  good: ['effective', 'beneficial', 'favorable', 'excellent', 'solid'],
  bad: ['adverse', 'unfavorable', 'poor', 'detrimental', 'negative'],
  many: ['numerous', 'several', 'multiple', 'countless', 'various'],
  very: ['extremely', 'highly', 'remarkably', 'exceptionally', 'truly'],
  fast: ['rapid', 'quick', 'swift', 'speedy', 'prompt'],
  quick: ['rapid', 'fast', 'swift', 'prompt', 'brief'],
  think: ['believe', 'consider', 'assume', 'feel', 'reckon'],
  believe: ['think', 'consider', 'maintain', 'hold'],
  need: ['require', 'demand', 'necessitate', 'want'],
  want: ['desire', 'seek', 'wish', 'aim for'],
  get: ['obtain', 'acquire', 'receive', 'gain', 'secure'],
  give: ['provide', 'offer', 'supply', 'deliver', 'grant'],
  provide: ['offer', 'supply', 'deliver', 'furnish', 'give'],
  find: ['discover', 'locate', 'identify', 'uncover', 'detect'],
  change: ['alter', 'modify', 'transform', 'adjust', 'shift'],
  improve: ['enhance', 'boost', 'refine', 'upgrade', 'strengthen'],
  increase: ['grow', 'expand', 'rise', 'elevate', 'amplify'],
  reduce: ['decrease', 'lower', 'minimize', 'curtail', 'diminish'],
  start: ['begin', 'initiate', 'commence', 'launch', 'open'],
  end: ['conclude', 'finish', 'terminate', 'complete', 'wrap up'],
  work: ['operate', 'function', 'perform', 'labor', 'collaborate'],
  problem: ['issue', 'challenge', 'difficulty', 'obstacle', 'concern'],
  solution: ['resolution', 'remedy', 'answer', 'approach', 'fix'],
  idea: ['concept', 'notion', 'thought', 'proposal', 'insight'],
  way: ['method', 'approach', 'manner', 'technique', 'strategy'],
  people: ['individuals', 'users', 'folks', 'citizens', 'persons'],
  often: ['frequently', 'regularly', 'commonly', 'repeatedly'],
  always: ['consistently', 'constantly', 'invariably', 'perpetually'],
  usually: ['typically', 'generally', 'normally', 'ordinarily'],
  however: ['nevertheless', 'nonetheless', 'yet', 'still', 'conversely'],
  therefore: ['consequently', 'thus', 'hence', 'accordingly'],
  because: ['since', 'as', 'given that', 'due to the fact that'],
  also: ['additionally', 'furthermore', 'moreover', 'besides'],
  but: ['yet', 'however', 'nevertheless', 'though'],
  different: ['distinct', 'diverse', 'varied', 'alternative', 'unique'],
  same: ['identical', 'similar', 'equivalent', 'comparable'],
  new: ['novel', 'fresh', 'modern', 'recent', 'innovative'],
  old: ['traditional', 'classic', 'aged', 'outdated', 'former'],
  easy: ['simple', 'effortless', 'straightforward', 'uncomplicated'],
  hard: ['challenging', 'difficult', 'demanding', 'tough', 'complex'],
  clear: ['obvious', 'evident', 'transparent', 'explicit', 'lucid'],
  understand: ['comprehend', 'grasp', 'perceive', 'recognize', 'realize'],
  explain: ['clarify', 'describe', 'elaborate on', 'outline', 'detail'],
  write: ['compose', 'draft', 'author', 'craft', 'pen'],
  read: ['review', 'examine', 'peruse', 'scan', 'study'],
  learn: ['discover', 'master', 'acquire', 'grasp', 'absorb'],
  teach: ['instruct', 'educate', 'train', 'mentor', 'guide'],
  build: ['construct', 'develop', 'assemble', 'establish', 'forge'],
  best: ['optimal', 'finest', 'premier', 'top', 'ideal'],
  better: ['superior', 'enhanced', 'improved', 'preferable'],
  great: ['remarkable', 'outstanding', 'exceptional', 'wonderful'],
  amazing: ['astonishing', 'extraordinary', 'incredible', 'impressive'],
  interesting: ['engaging', 'compelling', 'fascinating', 'intriguing'],
  effective: ['efficient', 'productive', 'potent', 'successful'],
  modern: ['contemporary', 'current', 'up-to-date', 'cutting-edge'],
  technology: ['tech', 'innovation', 'digital tools', 'systems'],
  information: ['data', 'details', 'knowledge', 'insights', 'facts'],
  process: ['procedure', 'workflow', 'mechanism', 'operation'],
  result: ['outcome', 'consequence', 'effect', 'finding'],
  system: ['framework', 'structure', 'network', 'platform'],
  part: ['component', 'element', 'section', 'portion', 'segment'],
  place: ['location', 'area', 'spot', 'setting', 'venue'],
  time: ['period', 'duration', 'moment', 'era', 'interval'],
  world: ['globe', 'society', 'planet', 'realm'],
  life: ['existence', 'living', 'experience', 'journey'],
  study: ['research', 'analysis', 'investigation', 'examination'],
  report: ['document', 'summary', 'account', 'briefing'],
  allow: ['permit', 'enable', 'let', 'authorize'],
  prevent: ['stop', 'hinder', 'avert', 'block', 'prohibit'],
  require: ['need', 'demand', 'call for', 'necessitate'],
  include: ['contain', 'involve', 'encompass', 'incorporate'],
  consider: ['evaluate', 'examine', 'contemplate', 'regard'],
  develop: ['create', 'cultivate', 'formulate', 'advance'],
  ensure: ['guarantee', 'verify', 'confirm', 'secure'],
  maintain: ['preserve', 'sustain', 'uphold', 'keep'],
  achieve: ['accomplish', 'attain', 'reach', 'fulfill'],
  support: ['back', 'assist', 'uphold', 'endorse', 'reinforce'],
};

const SIMPLE_MAP = {
  utilize: ['use'],
  demonstrate: ['show'],
  approximately: ['about', 'around'],
  consequently: ['so'],
  nevertheless: ['still', 'but'],
  furthermore: ['also'],
  additionally: ['also'],
  obtain: ['get'],
  assist: ['help'],
  sufficient: ['enough'],
  commence: ['start', 'begin'],
  terminate: ['end', 'stop'],
  numerous: ['many'],
  substantial: ['big', 'large'],
  facilitate: ['help'],
  comprehend: ['understand'],
  endeavor: ['try'],
  implement: ['use', 'do'],
  subsequently: ['later', 'then'],
};

const PHRASE_REPLACEMENTS = [
  { pattern: /\bin order to\b/gi, replacement: 'to', modes: ['Shorten', 'Simple', 'Fluency', 'Natural'] },
  { pattern: /\bdue to the fact that\b/gi, replacement: 'because', modes: ['Shorten', 'Simple', 'Fluency', 'Natural'] },
  { pattern: /\ba large number of\b/gi, replacement: 'many', modes: ['Shorten', 'Simple', 'Fluency'] },
  { pattern: /\bat this point in time\b/gi, replacement: 'now', modes: ['Shorten', 'Simple', 'Natural'] },
  { pattern: /\bfor the purpose of\b/gi, replacement: 'for', modes: ['Shorten', 'Simple'] },
  { pattern: /\bdo not\b/gi, replacement: "don't", modes: ['Natural', 'Simple', 'Creative'] },
  { pattern: /\bcannot\b/gi, replacement: "can't", modes: ['Natural', 'Simple'] },
  { pattern: /\bit is\b/gi, replacement: "it's", modes: ['Natural'] },
  { pattern: /\bthat is\b/gi, replacement: "that's", modes: ['Natural'] },
  { pattern: /\bdon't\b/gi, replacement: 'do not', modes: ['Formal', 'Academic'] },
  { pattern: /\bcan't\b/gi, replacement: 'cannot', modes: ['Formal', 'Academic'] },
  { pattern: /\bit's\b/gi, replacement: 'it is', modes: ['Formal', 'Academic'] },
  { pattern: /\bwon't\b/gi, replacement: 'will not', modes: ['Formal', 'Academic'] },
  { pattern: /\bisn't\b/gi, replacement: 'is not', modes: ['Formal', 'Academic'] },
  { pattern: /\bso\b(?=\s+[a-z])/gi, replacement: 'consequently', modes: ['Academic', 'Formal'] },
  { pattern: /\bbecause\b/gi, replacement: 'given that', modes: ['Academic', 'Formal'] },
  { pattern: /\balso\b/gi, replacement: 'furthermore', modes: ['Academic', 'Formal'] },
];

function matchCase(original, replacement) {
  if (!original) return replacement;
  if (original === original.toUpperCase() && original.length > 1) {
    return replacement.toUpperCase();
  }
  if (original[0] === original[0].toUpperCase()) {
    return replacement.charAt(0).toUpperCase() + replacement.slice(1);
  }
  return replacement.toLowerCase();
}

function runParaphraseEngine(input, mode = 'Standard', synonymLevel = 2, frozenWords = [], seedOffset = 0) {
  const trimmed = (input || '').trim();
  if (!trimmed) {
    return {
      tokens: [],
      plainText: '',
      stats: {
        originalWords: 0,
        paraphrasedWords: 0,
        changedCount: 0,
        changePercentage: 0,
        sentences: 0,
        characters: 0,
      },
    };
  }

  const frozenSet = new Set(frozenWords.map((w) => w.toLowerCase().trim()).filter(Boolean));
  let workingText = trimmed;

  const phraseChanges = [];
  for (const rule of PHRASE_REPLACEMENTS) {
    if (rule.modes.includes(mode)) {
      workingText = workingText.replace(rule.pattern, (match) => {
        const cased = matchCase(match, rule.replacement);
        phraseChanges.push({ replaced: cased, original: match });
        return cased;
      });
    }
  }

  if (mode === 'Expand') {
    workingText = workingText.replace(/\. ([A-Z])/g, (m, p1, offset) => {
      if (offset < 120) {
        return `. In addition, ${p1.toLowerCase()}`;
      }
      return m;
    });
  }

  const rawTokens = workingText.split(/(\s+|[.,!?;:"'()—–-]+)/g).filter((t) => t.length > 0);
  const thresholdMap = { 1: 0.25, 2: 0.45, 3: 0.7, 4: 0.92 };
  let threshold = thresholdMap[synonymLevel] ?? 0.5;
  if (mode === 'Fluency') threshold = Math.min(threshold, 0.35);
  if (mode === 'Creative') threshold = Math.max(threshold, 0.75);

  const tokens = [];
  let changedCount = 0;
  let wordIndex = 0;

  for (let i = 0; i < rawTokens.length; i++) {
    const raw = rawTokens[i];
    const isWord = /^[a-zA-Z]+$/.test(raw);

    if (!isWord) {
      tokens.push({ id: `tok-${i}`, text: raw, changed: false });
      continue;
    }

    wordIndex++;
    const lower = raw.toLowerCase();

    if (frozenSet.has(lower)) {
      tokens.push({ id: `tok-${i}`, text: raw, changed: false });
      continue;
    }

    const phraseHit = phraseChanges.find((p) => p.replaced.toLowerCase().includes(lower));
    let candidates;
    if (mode === 'Simple' && SIMPLE_MAP[lower]) {
      candidates = SIMPLE_MAP[lower];
    } else if (SYNONYMS[lower]) {
      candidates = SYNONYMS[lower];
    }

    const hash = ((wordIndex * 31 + seedOffset * 17 + lower.charCodeAt(0)) % 100) / 100;

    if (candidates && candidates.length > 0 && hash < threshold) {
      const pickIdx = (wordIndex + seedOffset) % candidates.length;
      const chosen = matchCase(raw, candidates[pickIdx]);
      const alts = [raw, ...candidates.filter((_, idx) => idx !== pickIdx).map((c) => matchCase(raw, c))];
      changedCount++;
      tokens.push({
        id: `tok-${i}`,
        text: chosen,
        original: raw,
        changed: true,
        changeType: phraseHit ? 'phrase' : 'synonym',
        alternatives: alts,
      });
    } else if (phraseHit) {
      changedCount++;
      tokens.push({
        id: `tok-${i}`,
        text: raw,
        original: phraseHit.original,
        changed: true,
        changeType: 'structure',
        alternatives: [phraseHit.original],
      });
    } else {
      tokens.push({ id: `tok-${i}`, text: raw, changed: false });
    }
  }

  const plainText = tokens.map((t) => t.text).join('');
  const originalWords = trimmed.split(/\s+/).filter(Boolean).length;
  const paraphrasedWords = plainText.split(/\s+/).filter(Boolean).length;
  const sentences = plainText.split(/[.!?]+/).filter((s) => s.trim().length > 0).length || (plainText ? 1 : 0);

  return {
    tokens,
    plainText,
    stats: {
      originalWords,
      paraphrasedWords,
      changedCount,
      changePercentage: originalWords > 0 ? Math.min(100, Math.round((changedCount / originalWords) * 100)) : 0,
      sentences,
      characters: plainText.length,
    },
  };
}

const historyStore = [];

app.post('/api/paraphrase', (req, res) => {
  const { text, mode = 'Standard', synonymLevel = 2, frozenWords = [], seedOffset = 0 } = req.body || {};
  const result = runParaphraseEngine(text, mode, synonymLevel, frozenWords, seedOffset);
  if (result.plainText) {
    historyStore.unshift({
      id: Date.now().toString(),
      mode,
      original: text,
      paraphrased: result.plainText,
      timestamp: new Date().toISOString(),
    });
    if (historyStore.length > 20) historyStore.pop();
  }
  res.json(result);
});

app.post('/api/compare', (req, res) => {
  const { text, synonymLevel = 2, frozenWords = [], seedOffset = 0 } = req.body || {};
  const modes = ['Standard', 'Fluency', 'Natural', 'Formal', 'Academic', 'Creative'];
  const comparisons = modes.map((m) => ({
    mode: m,
    ...runParaphraseEngine(text, m, synonymLevel, frozenWords, seedOffset),
  }));
  res.json({ comparisons });
});

app.post('/api/grammar', (req, res) => {
  const { text = '' } = req.body || {};
  const issues = [];
  let corrected = text;

  const rules = [
    { regex: /\bteh\b/gi, fix: 'the', message: 'Spelling: "teh" should be "the"' },
    { regex: /\brecieve\b/gi, fix: 'receive', message: 'Spelling: "recieve" should be "receive"' },
    { regex: /\bseperate\b/gi, fix: 'separate', message: 'Spelling: "seperate" should be "separate"' },
    { regex: /\balot\b/gi, fix: 'a lot', message: 'Spacing: "alot" should be "a lot"' },
    { regex: /\s{2,}/g, fix: ' ', message: 'Extra whitespace detected' },
    { regex: /\bi\b/g, fix: 'I', message: 'Capitalize pronoun "I"' },
  ];

  for (const rule of rules) {
    if (rule.regex.test(corrected)) {
      issues.push({ message: rule.message, suggestion: rule.fix });
      corrected = corrected.replace(rule.regex, rule.fix);
    }
  }

  res.json({
    original: text,
    corrected,
    issues,
    issueCount: issues.length,
  });
});

app.post('/api/summarize', (req, res) => {
  const { text = '', length = 'short' } = req.body || {};
  const sentences = text
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);

  if (sentences.length === 0) {
    return res.json({ summary: '', bullets: [], originalSentences: 0 });
  }

  const ratio = length === 'short' ? 0.35 : length === 'medium' ? 0.55 : 0.75;
  const keepCount = Math.max(1, Math.min(sentences.length, Math.ceil(sentences.length * ratio)));
  const selected = sentences.slice(0, keepCount);

  res.json({
    summary: selected.join(' '),
    bullets: selected,
    originalSentences: sentences.length,
  });
});

app.get('/api/history', (_req, res) => {
  res.json({ history: historyStore });
});

function detectAiContent(text) {
  const trimmed = (text || '').trim();
  if (!trimmed) {
    return { aiScore: 0, aiGeneratedScore: 0, aiRefinedScore: 0, humanScore: 100, verdict: 'No text provided', sentences: [] };
  }

  const aiPhrases = [
    'machine learning models',
    'to identify patterns',
    'actionable insights',
    'iterative cycles',
    'design science research',
    'to address this issue',
    'taken together',
    'decision-making process',
    'predictive modelling',
    'web-based interface',
    'furthermore',
    'moreover',
    'consequently',
    'in conclusion',
    'it is important to note',
    "in today's world",
    'delve into',
    'crucial role',
    'comprehensive',
    'utilize',
    'additionally',
    'nevertheless',
    'smart tools',
    'to spot trends',
    'useful takeaways',
    'step-by-step rounds',
    'practical design labor',
    'to fix this',
    'how choices are made',
    'forecasting',
    'web app',
  ];

  const flaggedPhrases = [];
  const lowerFull = trimmed.toLowerCase();
  for (const phrase of aiPhrases) {
    if (lowerFull.includes(phrase)) {
      flaggedPhrases.push(phrase);
    }
  }

  const triggers = [];
  const allWords = trimmed.split(/\s+/).filter(Boolean);
  const rawSentences = trimmed.split(/(?<=[.!?])\s+/).filter(Boolean);
  const lengths = rawSentences.map((s) => s.split(/\s+/).filter(Boolean).length);
  const avgLen = lengths.length ? lengths.reduce((a, b) => a + b, 0) / lengths.length : 0;
  const variance =
    lengths.length > 1
      ? lengths.reduce((a, b) => a + Math.pow(b - avgLen, 2), 0) / lengths.length
      : 0;

  if (avgLen > 22) triggers.push('Overly complex sentences');
  if (rawSentences.some((s) => (s.match(/,|;/g) || []).length >= 3)) triggers.push('Clause stacking');
  if (lengths.length >= 2 && variance < 12) triggers.push('Uniform sentence length');
  if (flaggedPhrases.length >= 2) triggers.push('AI-associated bigrams & predictable academic phrasing');

  const abstractNouns = allWords.filter((w) => /(tion|ment|ity)$/i.test(w)).length;
  if (allWords.length > 10 && abstractNouns / allWords.length > 0.12) {
    triggers.push('Abstract noun overuse (-tion, -ment, -ity)');
  }
  if (!/['’]/.test(trimmed) && allWords.length > 15) {
    triggers.push('Overly formal tone / no contractions');
  }
  if (triggers.length === 0 && flaggedPhrases.length > 0) {
    triggers.push('Generic context-neutral writing');
  }

  const sentenceResults = rawSentences.map((s) => {
    const lower = s.toLowerCase();
    const wordCount = s.split(/\s+/).filter(Boolean).length;
    let score = 20;
    const reasons = [];

    for (const phrase of aiPhrases) {
      if (lower.includes(phrase)) {
        score += 22;
        reasons.push(`Formal/AI transition: "${phrase}"`);
      }
    }
    if (wordCount >= 18 && wordCount <= 32) {
      score += 15;
      reasons.push('Uniform medium-long sentence structure');
    }
    if (!/['’]/.test(s) && wordCount > 10) {
      score += 10;
      reasons.push('No contractions detected');
    }

    const capped = Math.min(98, Math.max(5, score));
    return {
      text: s,
      aiProbability: capped,
      reason: reasons[0] || 'Natural phrasing',
    };
  });

  const avgScore =
    sentenceResults.length > 0
      ? Math.round(sentenceResults.reduce((acc, item) => acc + item.aiProbability, 0) / sentenceResults.length)
      : 0;

  const aiRefinedScore = avgScore >= 25 ? Math.min(35, Math.round(avgScore * 0.28)) : 0;
  const aiGeneratedScore = Math.max(0, avgScore - aiRefinedScore);
  const humanScore = Math.max(0, 100 - avgScore);

  let verdict = 'Likely Human-Written';
  if (avgScore >= 65) verdict = 'Likely AI-Generated';
  else if (avgScore >= 40) verdict = 'Mixed / AI-Assisted';

  return {
    aiScore: avgScore,
    aiGeneratedScore,
    aiRefinedScore,
    humanScore,
    verdict,
    sentences: sentenceResults,
  };
}

app.post('/api/ai-detector', (req, res) => {
  const { text = '' } = req.body || {};
  res.json(detectAiContent(text));
});

app.post('/api/humanize-loop', (req, res) => {
  const { text = '' } = req.body || {};
  let current = text.trim();
  if (!current) {
    return res.json({ humanizedText: '', passes: 0, detection: detectAiContent('') });
  }

  let passes = 0;
  let detection = detectAiContent(current);

  const aiCleanupRules = [
    [/\bFurthermore,?\s*/gi, 'Also, '],
    [/\bMoreover,?\s*/gi, 'Plus, '],
    [/\bConsequently,?\s*/gi, 'So, '],
    [/\bNevertheless,?\s*/gi, 'Still, '],
    [/\bAdditionally,?\s*/gi, 'Also, '],
    [/\bIn conclusion,?\s*/gi, 'To wrap up, '],
    [/\bIt is important to note that\s*/gi, 'Keep in mind that '],
    [/\bin today's world\b/gi, 'nowadays'],
    [/\bdelve into\b/gi, 'explore'],
    [/\bcrucial role\b/gi, 'big part'],
    [/\bcomprehensive\b/gi, 'full'],
    [/\butilize\b/gi, 'use'],
    [/\bmachine learning models\b/gi, 'smart tools'],
    [/\bto identify patterns\b/gi, 'to spot trends'],
    [/\bactionable insights\b/gi, 'useful takeaways'],
    [/\biterative cycles\b/gi, 'step-by-step rounds'],
    [/\bdesign science research\b/gi, 'practical design work'],
    [/\bto address this issue\b/gi, 'to fix this'],
    [/\btaken together\b/gi, 'overall'],
    [/\bdecision-making process\b/gi, 'how choices are made'],
    [/\bpredictive modelling\b/gi, 'forecasting'],
    [/\bweb-based interface\b/gi, 'web app'],
  ];

  while (detection.aiScore >= 40 && passes < 3) {
    passes++;
    for (const [pattern, replacement] of aiCleanupRules) {
      current = current.replace(pattern, replacement);
    }
    const paraphrased = runParaphraseEngine(current, 'Natural', 4, [], passes);
    current = paraphrased.plainText;
    detection = detectAiContent(current);
  }

  res.json({
    humanizedText: current,
    passes,
    detection,
  });
});

app.post('/api/writing-assistant', (req, res) => {
  const { text = '' } = req.body || {};
  const trimmed = text.trim();
  if (!trimmed) {
    return res.json({
      wordCount: 0,
      readingTimeSec: 0,
      tone: 'Neutral',
      clarityScore: 0,
      suggestions: [],
    });
  }

  const words = trimmed.split(/\s+/).filter(Boolean);
  const sentences = trimmed.split(/[.!?]+/).filter((s) => s.trim().length > 0);
  const avgWordsPerSentence = sentences.length > 0 ? words.length / sentences.length : words.length;

  const suggestions = [];
  if (avgWordsPerSentence > 22) {
    suggestions.push('Some sentences are quite long. Consider splitting them for better readability.');
  }
  if (/\bvery\b/i.test(trimmed)) {
    suggestions.push('Replace weak intensifiers like "very" with stronger, more specific verbs or adjectives.');
  }
  if (/\bin order to\b/i.test(trimmed)) {
    suggestions.push('Tighten "in order to" to "to" for more concise writing.');
  }
  if (suggestions.length === 0) {
    suggestions.push('Your writing looks clear, balanced, and well-structured!');
  }

  const clarityScore = Math.max(55, Math.min(98, Math.round(100 - Math.max(0, avgWordsPerSentence - 15) * 1.8)));
  const tone = /\b(furthermore|consequently|utilize|therefore)\b/i.test(trimmed)
    ? 'Formal / Academic'
    : /\b(hey|awesome|cool|don't|can't)\b/i.test(trimmed)
      ? 'Casual / Conversational'
      : 'Neutral / Clear';

  res.json({
    wordCount: words.length,
    readingTimeSec: Math.max(1, Math.round((words.length / 200) * 60)),
    tone,
    clarityScore,
    suggestions,
  });
});

app.get('/api/dataset', (_req, res) => {
  try {
    if (fs.existsSync(DATASET_PATH)) {
      const data = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf-8'));
      return res.json({ entries: data });
    }
  } catch {}
  res.json({ entries: [] });
});

app.post('/api/dataset', (req, res) => {
  const { original, humanized, label = 'human' } = req.body || {};
  if (!original || !humanized) {
    return res.status(400).json({ error: 'original and humanized fields are required' });
  }
  let entries = [];
  try {
    if (fs.existsSync(DATASET_PATH)) {
      entries = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf-8'));
    }
  } catch {}
  entries.unshift({
    id: Date.now().toString(),
    original,
    humanized,
    label,
    createdAt: new Date().toISOString(),
  });
  fs.writeFileSync(DATASET_PATH, JSON.stringify(entries.slice(0, 200), null, 2));
  res.json({ saved: true, count: entries.length });
});

app.get('/api/ollama/status', async (_req, res) => {
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 1500);
    const resp = await fetch('http://127.0.0.1:11434/api/tags', { signal: controller.signal });
    clearTimeout(timeout);
    if (!resp.ok) throw new Error('Ollama not ready');
    const data = await resp.json();
    const models = (data.models || []).map((m) => m.name);
    return res.json({ connected: true, models, activeModel: models[0] || OLLAMA_MODEL });
  } catch {
    return res.json({ connected: false, models: [], activeModel: 'local-engine' });
  }
});

app.post('/api/ollama/paraphrase', async (req, res) => {
  const { text = '', mode = 'Natural' } = req.body || {};
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    const resp = await fetch(OLLAMA_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        model: OLLAMA_MODEL,
        prompt: `Rewrite the following text in a ${mode} human-written style without changing its meaning:\n\n${text}`,
        stream: false,
      }),
    });
    clearTimeout(timeout);
    if (!resp.ok) throw new Error('Ollama unavailable');
    const data = await resp.json();
    return res.json({ source: 'ollama', model: OLLAMA_MODEL, plainText: data.response?.trim() || '' });
  } catch {
    const fallback = runParaphraseEngine(text, mode, 2, [], 0);
    return res.json({ source: 'local-engine', ...fallback });
  }
});

// Serve the production React/Vite build from dist/ on port 3001.
app.use(express.static(DIST_PATH));
app.use((req, res, next) => {
  if (req.method !== 'GET' || req.path.startsWith('/api/')) return next();
  return res.sendFile(path.join(DIST_PATH, 'index.html'), (error) => {
    if (error) next(error);
  });
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`Humanizer AI (React + Express) running on http://0.0.0.0:${PORT}`);
  console.log(`FastAPI backend: ${FASTAPI_URL}`);
});
