// Shapes returned by POST /api/v1/paraphrase/interactive.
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
