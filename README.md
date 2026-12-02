# HumaniseAI

**Local AI writing and text intelligence platform.**
HumaniseAI combines a configurable writing studio, an independent AI-likeness detector, comparison and quality-assurance tools, document processing, and a detector-robustness lab. It runs entirely on your machine.

> **No third-party LLM.** The current release uses a deterministic transformation engine and a lexicon learned from human rewrites. It does not call OpenAI, Anthropic, Google, Hugging Face inference, or any other hosted model. No API keys are required.

---

## Why this design

The architecture follows the supplied *Refined complete architecture for HumaniseAI*:

- **Human-Written mode is a writing mode**, not a detector or a separate application. It shares one engine with Academic, Formal, Simple, Flowing, Informal, Expand, Shorten, Paraphrase, Free and Standard modes.
- **AI detection is an independent analytical operation.** It reports linguistic characteristics and uncertainty; it never claims proof of authorship and is not the objective of Human-Written mode.
- **Quality assurance is explicit.** Citations, numbers, named entities, terminology, structure, readability and completeness are checked and flagged for human review.
- **Local first.** SQLite, local files, no telemetry, no cloud dependency.

The implementation is a modular monolith: distinct services behind a FastAPI application, with a local web interface and a CLI.

## Features

| Module | What it does |
| --- | --- |
| Humaniser Editor | Competitor-style workspace: selectable sentences, floating Improve / Rewrite / Continue writing / Cite / Shorten actions, highlighted tells, score card with the three-way split, "Why it triggers AI detection?" findings, plagiarism panel |
| Readiness Audit | Ranks the properties that make a draft read as machine-written (formulaic phrases, stock openers, uniform rhythm, elevated vocabulary, hedging, passive, contraction and repetition patterns) with a concrete editing action per finding |
| Grammar check and repair | Ten rule families (articles, doubled words, apostrophes, agreement, mass nouns, quantifier agreement, heteronyms such as practice/practise, affect/effect, sentence run-ons, split words) with a suggested repair each; `/grammar/fix` applies only the unambiguous ones and reports before/after counts |
| Tone presets | Academic / Formal / Simple / Casual / Natural / Concise / Expanded, each pinned to its own voice for the whole loop (`/tones`, `/retone`) |
| Inline synonyms | Click any word in the editor for same-word-class alternatives. Function words and claim-strength words (`significant`, `may`, `not`) are explicitly refused rather than given a risky swap (`/synonyms`) |
| Rewrite-and-verify coach | Rewrites, re-audits and repeats up to four passes, stopping on `clean`, `no_change`, `no_further_action` or budget, and returning every attempt with its before/after numbers |
| Originality check | Local 8-gram comparison against sources you supply (pasted text or a folder of TXT/MD/DOCX/PDF), with located excerpts and an explicit "this never searches the web" scope note |
| AI Writing Studio | Ten writing modes, rewrite intensity, writing level, tone, British/American convention, preservation controls, custom style instructions |
| Human-Written mode | Reduces formulaic phrasing, varies sentences, uses natural vocabulary and contractions while preserving meaning, citations and terminology |
| Academic Writing | Academic register with citations, technical terms and qualifications protected |
| Paraphrasing | Restructures clauses (not just words) while preserving meaning |
| AI Detector | Overall AI-likeness estimate, three-way probability split, uncertainty band, sentence and paragraph analysis, explanations with examples, HTML/JSON/PDF reports |
| Comparison Studio | Word/sentence diff, content similarity, additions/deletions/replacements |
| Quality Assurance | Citation, numerical, named-entity, terminology, structure, readability, repetition, grammar and completeness checks |
| Document Studio | Import TXT/Markdown/DOCX/PDF, batch extraction, section-aware rewriting, export TXT/DOCX/PDF, optional local OCR |
| Robustness Lab | RAID-style adversarial attacks for defensive detector evaluation |
| History & Settings | Local session history, custom styles, browser defaults |
| Model Management | Engine status, lexicon provenance, optional local detector training, OCR status |
| Writing Evaluation | Side-by-side mode comparison on readability, sentence variation, formulaic phrasing and preservation checks |
| Local storage layer | SQLite indexes plus a content-addressed file cache, automatic expiry/LRU eviction and one-command maintenance |

## Quick start

### 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,ml]'
```

Python 3.10+ is required. The `ml` extra is only needed to train a local detector; the writing engine and heuristic detector work without it.

### 2. Build the human-rewrite lexicon (recommended)

The writing engine ships with a small fallback lexicon. For the full data-driven experience, build the lexicon from [ASSET](https://github.com/facebookresearch/asset), a dataset of human sentence simplifications:

```bash
humaniseai build-lexicon --export-examples
```

This downloads ASSET into `data/raw/asset`, aligns originals with their ten human references, and writes `data/processed/asset_lexicon.json`. Nothing is committed to Git. If you already have ASSET, use `--source-dir /path/to/asset/dataset`.

### 3. Run the application

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** for the web interface and **http://localhost:8000/docs** for the OpenAPI documentation.

### 4. Use the CLI

```bash
humaniseai info
humaniseai write --mode human_written --seed 42 < input.txt > output.txt
humaniseai write --mode academic --report report.json < draft.txt
humaniseai detect draft.txt --output-dir reports
humaniseai evaluate draft.txt --modes human_written,simple,academic
humaniseai robustness --attack zero_width_space < input.txt
humaniseai robustness < input.txt > robustness.json
humaniseai serve --port 8000
```

## Writing modes

Modes are configuration profiles on the same engine. A profile is not just a set
of probabilities: each mode also selects a **register** (which phrasing map
rewrites formulaic language), a **sentence policy** (split, merge, vary or
restructure), and a **length policy**. That is what makes the modes genuinely
distinguishable instead of the same output at different intensities.

| Mode | Register | Sentence shaping | Length |
| --- | --- | --- | --- |
| Human-Written | neutral | varies rhythm (splits long, joins short) | neutral |
| Academic | formal | preserves | neutral |
| Formal | formal | preserves | neutral |
| Standard | neutral | balanced | neutral |
| Simple | simple | splits long sentences | neutral |
| Flowing | neutral | merges short sentences | neutral |
| Informal | casual | balanced | neutral |
| Free | neutral | balanced (driven by custom instructions) | neutral |
| Expand | neutral | balanced | adds framing, never facts |
| Shorten | neutral | balanced | condenses wordiness |
| Paraphrase | neutral | restructures clauses | neutral |

Example request:

```json
{
  "mode": "human_written",
  "rewrite_level": "balanced",
  "writing_level": "fairly_easy",
  "tone": "academic",
  "language": "british_english",
  "preserve_meaning": true,
  "preserve_citations": true,
  "preserve_structure": true,
  "preserve_technical_terms": true,
  "seed": 42
}
```

`POST /api/v1/humanize` is a convenience endpoint that forces `mode = human_written`; `/paraphrase` and `/academic` work the same way. All of them call the shared writing service.

Every response reports the resolved policy, e.g.
`"policy": {"register": "formal", "sentence_policy": "preserve", "length_policy": "neutral"}`
alongside the classic `config`, so a mode's behaviour is inspectable rather than
implied.

### Where the quality comes from: data, but curated data

The engine prefers learned substitutions from ASSET (1,113 aligned source words
in the shipped run) and falls back to a bundled lexicon. More data was **not**
automatically better:

- Learned alignment pairs include frequent but semantically unsafe swaps such as
  `significant → large` and `implemented → used`. `ai_engine/resources/lexicon_blocklist.json`
  blocks those source/target pairs at load time, for every lexicon.
- Curated, hand-checked pairs always take precedence over learned ones, so adding
  a bigger dataset cannot silently regress known-good behaviour.
- Register maps (neutral / formal / casual / simple) are separate curated files,
  and each distinct replacement is used at most once per document, so text does
  not end up peppered with the same marker.

Substitutions also carry inflection (`initiatives → efforts`,
`learning → learning`), and an article-agreement pass fixes `a issue → an issue`
after swaps.

Custom style instructions are intentionally rule-based and documented. Recognised phrases include `no contractions`, `short sentences`, `simple`/`plain`, `no spelling changes`, `no transitions`, and `formal`. Unknown instructions are ignored rather than sent to an external model.

### Optional OCR

Scanned PDFs require a local Tesseract installation plus the OCR extra (`pip install -e '.[ocr]'`). OCR is never performed by a cloud service. When unavailable, the API reports a clear error and the model status endpoint reports `ocr.available: false`.

## Rewriting quality: what is enforced, and how it is measured

A rewriter fails in four visible ways. Each has a mechanism and a number.

| Failure | Mechanism | Measured result |
| --- | --- | --- |
| Wrong synonym ("can *better* efficiency") | Every substitution is now same-word-class: a verb never becomes an adjective, a noun never becomes a verb, a plural keeps its number. Learned pairs are filtered at load time, not just at rewrite time | Word-class conflicts fell from **23.5%** of pairs to **6.7%** (human-written), and the remaining ones are same-class pairs whose class is ambiguous to the rule set |
| Invented words ("saided", "liking") | `normalise` never ships a form outside the known-word vocabulary; irregular past tenses are mapped explicitly, and a generated form must have a real stem | `long-term` no longer becomes `long-word`; `reported → said`, not `saided` |
| Formulaic phrasing left behind | A curated 400-pair register bank with `replace_all`, so two copies of "utilize" are both rewritten. Register files win on discourse markers, which keeps the modes audibly different | AI-isms per 100 words fell from **7.83 → 1.15** (human-written), **1.54** (simple), **3.26** (academic) |
| Broken sentences | Serial-list split guard, subject/predicate guard, phrase-deletion guard, stacked-marker cleanup, then a grammar repair pass | Grammar defects across the evaluation set fell **11 → 1** in every mode; broken sentence starts **→ 0** |

Reproduce it:

```bash
python scripts/eval_rewrite.py            # summary table, 8 samples x 6 modes
python scripts/eval_rewrite.py --verbose  # per-sample output and swaps
```

## Editor features and their honest limits

The Humaniser Editor mirrors the workflow of commercial humanisers: select a sentence, act on it, and watch the score card and explanations update. What differs is the claim being made.

| Action | What actually happens |
| --- | --- |
| Improve | Runs the coach loop on the selected sentence, shows the stop reason and the local before/after score |
| Rewrite / Shorten | One deterministic pass through the shared rewrite engine at maximum intensity |
| Continue writing | Returns three sentence openers, a scaffold, and a list of the evidence the draft is missing (no number, no named source, no example). No generative model runs locally, so it does not write the paragraph for you |
| Cite | Wraps the sentence as a quotation and adds an `(Author, Year, p. __)` placeholder, because rewriting a quote changes what someone said |
| Check plagiarism | 8-gram overlap against the sources you supply, with excerpts and a word count for the longest run. It does not search the web and is not a plagiarism database |

The score card reports the detector's own output, including its uncertainty band, and the three-way split is that detector's estimate — not a target to be gamed. The findings panel is written as editing guidance and never promises a score.

## AI detection: honest scope

The default detector is an **interpretable heuristic** based on published linguistic signals: sentence-length distribution, function-word ratio, word-length profile, self-repetition, formulaic phrasing, hedging, sentence starters, nominalisation, passive voice, contractions and pronoun use. Calibration reference points come from the detector report supplied with this project.

- It does **not** claim 96.3% accuracy or any other unverified figure.
- Every report includes an uncertainty band and a confidence level.
- Short, edited, translated or highly formulaic human writing can be misclassified.
- Do not use it as sole evidence in academic misconduct, employment, legal or other high-stakes decisions.

### Training it on your own data

The single most common mistake is training on AI text only, or on one model's
output only. A classifier learns whatever separates the two piles you give it,
so with no real human text it learns "my template" versus "my other template".
`build_detection_dataset.py` refuses that setup and builds a paired set instead:

```bash
# Paired set: ASSET originals (human) + ASSET simplifications (model) + this
# project's own AI text, split by source document with a near-duplicate guard.
python training/scripts/build_detection_dataset.py \
  --asset-dir data/raw/asset --include-asset-rewrites \
  --output data/detection/labelled.csv

# Add your own human writing (recommended: the domain you actually care about).
python training/scripts/build_detection_dataset.py \
  --human-dir ~/corpus/student-essays --output data/detection/labelled.csv

python training/scripts/train_detector.py data/detection/labelled.csv
python training/scripts/evaluate_detector.py data/detection/labelled.csv
```

Two rules are enforced by the builder, because both silently destroy accuracy:

* **the raw AI prompts are labelled AI**, not only this project's rewrites of
  them — otherwise the model has never seen plain AI text and scores it human;
* **the split is grouped by source document** with a Jaccard near-duplicate
  guard, so near-copies of the same text cannot sit on both sides.

Measured on the bundled ASSET pairs (630 documents, 80/20 grouped split):

| Model | Accuracy | F1 | ROC-AUC | Test rows |
| --- | --- | --- | --- | --- |
| Logistic regression over 30 linguistic features | 0.881 | 0.870 | 0.946 | 127 |

That number is honest but narrow: ASSET originals are Wikipedia sentences and
ASSET simplifications are one model's rewrites, so it measures "Wikipedia versus
simplified Wikipedia", not student essays versus ChatGPT. Feed it your own
domain data and re-read the holdout metrics before quoting them.

## Detector robustness (defensive research)

The Robustness Lab implements the black-box attacks from **RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors** (Dugan et al., ACL 2024):

| Attack | Default rate | Notes |
| --- | ---: | --- |
| Alternative spelling | 100% | American → British mapping |
| Article deletion | 50% | Removes a/an/the |
| Homoglyph | 100% | Cyrillic/Greek lookalikes |
| Insert paragraphs | 50% | Blank lines between sentences |
| Number swap | 50% | Random digit replacement |
| Misspelling | 20% | Common misspellings; frequency-ranked instead of GPT-2-ranked |
| Synonym | 50% | ASSET human-rewrite lexicon instead of BERT |
| Upper/lower | 5% | Case swapping |
| Whitespace | 20% | Intra-word spaces |
| Zero-width space | 100% | U+200B insertion |

The paper's paraphrase attack uses DIPPER/T5-11B. HumaniseAI does not call third-party models, so that attack is not reproduced; the local deterministic paraphrase mode is available separately. These attacks exist to measure and improve detector robustness, not to misrepresent authorship.

## Data provenance and licensing

- **ASSET** — Alva-Manchego et al. (2020), *ASSET: A Dataset for Tuning and Evaluation of Sentence Simplification Models with Multiple Rewriting Transformations*, ACL 2020. Licensed **CC BY-NC 4.0**. Downloaded on demand; not redistributed in this repository. The derived lexicon inherits the non-commercial condition.
- **American–British spelling map** — [hyperreality/American-British-English-Translator](https://github.com/hyperreality/American-British-English-Translator), MIT, vendored in `ai_engine/resources/spelling_en_us_to_gb.json`.
- **RAID** — Dugan et al. (2024), ACL 2024. Attack definitions and mutation rates are cited; no RAID data is redistributed.
- **Curated resources** — AI-phrase simplifications, contractions, misspellings, homoglyphs and the fallback lexicon are original to this project and released under the repository MIT licence.

See `docs/DATA.md` for dataset preparation and citation details.

## Local storage and performance

SQLite holds metadata, indexes and small records; large text payloads stay on the
local filesystem. That split keeps the database small and fast while making
repeated work cheap.

What is stored where:

- `storage/humaniseai.db` — SQLite in WAL mode with a bounded page cache,
  memory temp store and `synchronous = NORMAL`; indexes cover history ordering,
  document lookups and the cache index.
- `storage/cache/<namespace>/<key>.json` — content-addressed JSON payloads for
  `writing`, `detection` and `extraction`.
- `storage/documents`, `storage/reports` — uploaded documents and generated reports.

Cache keys are SHA-256 hashes of everything that affects the result, so a hit is
always safe: text hash plus full writing configuration plus an engine
fingerprint for writing, and text hash plus detector/model fingerprint for
detection. Document extraction keys on the file bytes, format and OCR flag, so
re-uploading the same PDF — including OCR — is free. Any engine or model reload
clears the affected namespaces. Entries expire after `HUMANISEAI_CACHE_TTL_SECONDS`
(default 7 days) and are evicted least-recently-used first. Small inputs are not
cached (default threshold 200 characters / 64 KB), because caching costs more
than the work.

Measured on a 28,000-character document with `python scripts/bench_perf.py`
(cold = first run, cached = median of repeats):

| Operation | Cold | Cached | Speedup |
| --- | --- | --- | --- |
| Detection (sentences + paragraphs) | ~31 ms | ~5.7 ms | ~5.5x |
| Writing (standard mode + QA) | ~57 ms | ~1.0 ms | ~58x |

Both paths return identical text, scores and change lists; only the persistence
call remains. API responses expose `cached: true` when a hit occurred, so the
behaviour is observable rather than hidden.

### What the CPU work bought

Profiling (not guesswork) found three avoidable costs inside the deterministic
engine. All three produced identical output before and after, verified by the
test suite:

| Change | Effect |
| --- | --- |
| Memoise syllable counting and per-sentence features (bounded LRU) | Detection 60 ms → 40 ms at 28k characters |
| One regex pass for formulaic-phrase counting instead of one scan per phrase | removed ~220 full-document scans per request |
| Bound the sentence splitter's start-of-sentence lookback | sentence segmentation ~2x faster |
| Reuse document features for single-paragraph text | no duplicate feature extraction |

Measured cold, before and after this change set (`python scripts/bench_perf.py`):

| Document | Detection before | Detection after | Writing before | Writing after |
| --- | --- | --- | --- | --- |
| 5,000 chars | 13.7 ms | 8.6 ms | 16.5 ms | 14.7 ms |
| 28,000 chars | 60.5 ms | 29.9 ms | 63.2 ms | 50.4 ms |
| 100,000 chars | 220.8 ms | 93.5 ms | 258.7 ms | 196.5 ms |
| 250,000 chars | 561.1 ms | 239.0 ms | 658.2 ms | 551.1 ms |

The caches are bounded (16,384 word forms, 8,192 sentences), so memory stays
flat on pathological input.

**Rejected after measuring:** chunked/streaming detection for very large
documents. It was 13–18% *slower* at 250k–1M characters because the per-chunk
feature extraction dominates, so it was removed rather than shipped as a
regression. Single-pass analysis stays.

**Batch processing** now runs independent documents on a bounded thread pool
(`min(files, CPUs, 4)` by default). Results keep input order and one bad file
still cannot fail the batch.

Tuning knobs (all optional, all local):

| Variable | Default | Purpose |
| --- | --- | --- |
| `HUMANISEAI_CACHE_ENABLED` | `1` | Turn the payload cache on or off |
| `HUMANISEAI_CACHE_TTL_SECONDS` | `604800` | Entry lifetime; `0` disables expiry |
| `HUMANISEAI_CACHE_MAX_MB` | `512` | Size budget before LRU eviction |
| `HUMANISEAI_CACHE_MAX_ENTRIES` | `2000` | Entry budget before LRU eviction |
| `HUMANISEAI_CACHE_MIN_CHARS` | `200` | Do not cache text shorter than this |
| `HUMANISEAI_CACHE_MIN_BYTES` | `65536` | Do not cache files smaller than this |
| `HUMANISEAI_SQLITE_CACHE_MB` | `16` | SQLite page cache per connection |
| `HUMANISEAI_BATCH_WORKERS` | `0` | Batch document threads; `0` = auto |

Maintenance:

```bash
# Inspect database and cache usage
humaniseai storage
humaniseai storage --json

# Clear cached payloads (all, or one namespace: writing | detection | extraction)
humaniseai storage --clear-cache --namespace detection

# Refresh query-planner statistics, checkpoint the WAL, prune the cache
humaniseai storage --optimize
```

The same operations are available over HTTP (`GET /api/v1/storage/status`,
`POST /api/v1/storage/cache/clear`, `POST /api/v1/storage/optimize`) and under
`cache` / `database` in `GET /api/v1/models/status`. Response compression (gzip
above 1 KB) is enabled for the larger JSON reports.

## Project structure

```text
ai_engine/             Shared writing engine, configuration, lexicon, transforms, readiness
                       audit, word-class rules, grammar checker/corrector, vocabulary guard
detection_engine/      Features, heuristic scoring, optional classifier, reports
document_processing/   TXT/DOCX/PDF extraction, export, segmentation
backend/app/           FastAPI application
  api/v1/              Writing, detection, comparison, documents, history, models
  services/            Writing, detection, comparison, quality, documents, history, cache
  database/            SQLite schema, tuned connections and persistence
frontend/              Local single-page web interface (no build step); editor.js is the Humaniser Editor
training/              Lexicon, rewrite-quality and detection datasets, detector training
scripts/               Performance benchmark (cold vs cached operations)
scripts/               Rewrite-quality evaluation, performance benchmark
tests/                 Unit, integration and API tests
docs/                  Architecture and data documentation
```

## Testing

```bash
pytest
ruff check ai_engine detection_engine document_processing backend tests training
```

The suite covers text utilities, mode behaviour, preservation guarantees, determinism, all ten RAID attacks, detection features and uncertainty, quality checks, lexicon construction, writing-mode evaluation, batch document processing, PDF reports, the cache (round-trip, expiry, LRU eviction, key safety), storage maintenance endpoints, memoisation equivalence, long-document index continuity, batch ordering/error isolation, **mode distinctness (every mode must produce different output)**, register vocabulary, inflection and article agreement, marker de-duplication, blocklisted learned pairs, and the full HTTP API, the readiness audit, the rewrite-and-verify coach, local originality matching with excerpt fidelity, quote detection, continuation scaffolds, hyphenated-word integrity, serial-list split safety, stacked-marker cleanup,
**word-class safety of every substitution**, grammar check/repair with the
practice/practise and affect/effect heteronyms, the phrase bank's register
distinctness, synonym refusal rules, tone-preset pinning, and the detection
dataset builder's two leakage rules.

A reproducible before/after benchmark for the caching layer:

```bash
python scripts/bench_perf.py --chars 28000 --repeats 5
python scripts/eval_rewrite.py        # rewrite quality: AI-isms, word-class errors, grammar
```

## Ethical use

HumaniseAI is a writing-quality and detector-robustness research tool. It is not designed to facilitate academic dishonesty, fabricated evidence, or deceptive misrepresentation of authorship. Human-Written mode improves natural expression and clarity; it does not promise undetectable output. Always review transformations, preserve citations and factual claims, and follow the policies of your institution or publisher.

## Licence

MIT for the source code. Third-party data retains its own licence as described above.