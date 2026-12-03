export type ParaphraseMode =
  | 'Standard'
  | 'Fluency'
  | 'Natural'
  | 'Formal'
  | 'Academic'
  | 'Simple'
  | 'Creative'
  | 'Expand'
  | 'Shorten'
  | 'Custom'
  | 'Humanize'
  | 'Journal'
  | 'Critical Literature Review';

export interface ParaphraseToken {
  id: string;
  text: string;
  original?: string;
  changed: boolean;
  changeType?: 'synonym' | 'phrase' | 'structure';
  alternatives?: string[];
}

export interface ParaphraseResult {
  tokens: ParaphraseToken[];
  plainText: string;
  stats: {
    originalWords: number;
    paraphrasedWords: number;
    changedCount: number;
    changePercentage: number;
    sentences: number;
    characters: number;
  };
}

const SYNONYMS: Record<string, string[]> = {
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

const SIMPLE_MAP: Record<string, string[]> = {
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

const PHRASE_REPLACEMENTS: Array<{
  pattern: RegExp;
  replacement: string;
  modes: ParaphraseMode[];
}> = [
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

function matchCase(original: string, replacement: string): string {
  if (!original) return replacement;
  if (original === original.toUpperCase() && original.length > 1) {
    return replacement.toUpperCase();
  }
  if (original[0] === original[0].toUpperCase()) {
    return replacement.charAt(0).toUpperCase() + replacement.slice(1);
  }
  return replacement.toLowerCase();
}

export function paraphraseText(
  input: string,
  mode: ParaphraseMode,
  synonymLevel: number, // 1 to 4
  frozenWords: string[] = [],
  seedOffset = 0
): ParaphraseResult {
  const trimmed = input.trim();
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

  // Apply phrase-level replacements for the selected mode
  const phraseChanges: Array<{ replaced: string; original: string }> = [];
  for (const rule of PHRASE_REPLACEMENTS) {
    if (rule.modes.includes(mode)) {
      workingText = workingText.replace(rule.pattern, (match) => {
        const cased = matchCase(match, rule.replacement);
        phraseChanges.push({ replaced: cased, original: match });
        return cased;
      });
    }
  }

  // Expand mode: add gentle transitional elaboration to first/second sentence if applicable
  if (mode === 'Expand') {
    workingText = workingText.replace(/\. ([A-Z])/g, (m, p1, offset) => {
      if (offset < 120) {
        return `. In addition, ${p1.toLowerCase()}`;
      }
      return m;
    });
  }

  // Tokenize preserving whitespace and punctuation
  const rawTokens = workingText.split(/(\s+|[.,!?;:"'()—–-]+)/g).filter((t) => t.length > 0);

  // Probability / aggressiveness based on synonymLevel (1..4) and mode
  const thresholdMap: Record<number, number> = {
    1: 0.25,
    2: 0.45,
    3: 0.7,
    4: 0.92,
  };
  let threshold = thresholdMap[synonymLevel] ?? 0.5;
  if (mode === 'Fluency') threshold = Math.min(threshold, 0.35);
  if (mode === 'Creative') threshold = Math.max(threshold, 0.75);

  const tokens: ParaphraseToken[] = [];
  let changedCount = 0;
  let wordIndex = 0;

  for (let i = 0; i < rawTokens.length; i++) {
    const raw = rawTokens[i];
    const isWord = /^[a-zA-Z]+$/.test(raw);

    if (!isWord) {
      tokens.push({
        id: `tok-${i}`,
        text: raw,
        changed: false,
      });
      continue;
    }

    wordIndex++;
    const lower = raw.toLowerCase();

    if (frozenSet.has(lower)) {
      tokens.push({
        id: `tok-${i}`,
        text: raw,
        changed: false,
      });
      continue;
    }

    // Check if this word was part of a phrase replacement
    const phraseHit = phraseChanges.find((p) => p.replaced.toLowerCase().includes(lower));

    let candidates: string[] | undefined;
    if (mode === 'Simple' && SIMPLE_MAP[lower]) {
      candidates = SIMPLE_MAP[lower];
    } else if (SYNONYMS[lower]) {
      candidates = SYNONYMS[lower];
    }

    // Deterministic pseudo-random decision based on wordIndex + seedOffset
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
      tokens.push({
        id: `tok-${i}`,
        text: raw,
        changed: false,
      });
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
