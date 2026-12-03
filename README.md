# HumaniseAI

**Local AI writing and text intelligence platform.**
HumaniseAI combines a configurable writing studio, an independent AI-likeness detector, comparison and quality-assurance tools, document processing, and a detector-robustness lab. It runs entirely on your machine.

> **Local-only AI.** The built-in deterministic engine always works offline. You can optionally enable an open-weight model through Ollama running on the same computer for context-aware rewriting. The adapter accepts loopback addresses only; no cloud LLM APIs or API keys are used.

---

## Why this design

The architecture follows the supplied *Refined complete architecture for HumaniseAI*:

- **Human-Written mode is a writing mode**, not a detector or a separate application. It shares one engine with Academic, Formal, Simple, Flowing, Informal, Expand, Shorten, Paraphrase, Free and Standard modes.
- **AI detection is an independent analytical operation.** It reports linguistic characteristics and uncertainty; it never claims proof of authorship and is not the objective of Human-Written mode.
- **Quality assurance is explicit.** Citations, numbers, named entities, terminology, structure, readability and completeness are checked and flagged for human review.
- **Local first.** SQLite, local files, no telemetry, no cloud dependency. Optional Ollama inference is restricted to localhost/loopback and falls back to the deterministic engine.

The primary UI is Humanizer AI (React + Vite), built into dist/ and served by Express on port 3001. Express proxies /api/v1/* requests to the FastAPI service on port 8000. FastAPI is API-only; it no longer serves the legacy frontend/ interface.

## Features

| Module | What it does |
| --- | --- |
| Humaniser Editor | Competitor-style workspace: selectable sentences, floating Improve / Rewrite / Continue writing / Cite / Shorten actions, highlighted tells, score card with the three-way split, "Why it triggers AI detection?" findings, plagiarism panel |
| Readiness Audit | Ranks the properties that make a draft read as machine-written (formulaic phrases, stock openers, uniform rhythm, elevated vocabulary, hedging, passive, contraction and repetition patterns) with a concrete editing action per finding |
| Rewrite-and-verify coach | Rewrites, re-audits and repeats up to four passes, stopping on `clean`, `no_change`, `no_further_action` or budget, and returning every attempt with its before/after numbers |
| Originality check | Local 8-gram comparison against sources you supply (pasted text or a folder of TXT/MD/DOCX/PDF), with located excerpts and an explicit "this never searches the web" scope note |
| AI Writing Studio | Eleven writing modes, rewrite intensity, writing level, tone, British/American convention, preservation controls, custom style instructions, optional local Ollama model |
| Writing Tools | Local-model grammar correction, short/medium/detailed summaries, translation into a named language, and context-aware continuation |
| Human-Written mode | Reduces formulaic phrasing, varies sentences, uses natural vocabulary and contractions while preserving meaning, citations and terminology |
| Academic Writing | Academic register with citations, technical terms and qualifications protected |
| Paraphrasing | Restructures clauses (not just words) while preserving meaning |
| AI Detector | Overall AI-likeness estimate, three-way probability split, uncertainty band, sentence and paragraph analysis, explanations with examples, HTML/JSON/PDF reports |
| Comparison Studio | Word/sentence diff, content similarity, additions/deletions/replacements |
| Quality Assurance | Citation, numerical, named-entity, terminology, structure, readability, repetition, grammar and completeness checks |
| Document Studio | Import TXT/Markdown/DOCX/PDF, batch extraction, section-aware rewriting, export TXT/DOCX/PDF, optional local OCR |
| Robustness Lab | RAID-style adversarial attacks for defensive detector evaluation |
| History & Settings | Local session history, custom styles, browser defaults |
| Model Management | Engine status, installed local Ollama models, lexicon provenance, optional local detector training, OCR status |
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

The React + Express application is the only user-facing interface. FastAPI runs as its Python API service behind Express.

Install the frontend dependencies once:

```bash
npm ci
```

In terminal 1, start FastAPI:

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

In terminal 2, build and start the React + Express application:

```bash
npm run build
npm start
```

Open **http://localhost:3001** for Humanizer AI. Express serves the production React build from `dist/` and proxies `/api/v1/*` requests to FastAPI on port 8000. FastAPI's API documentation is available at **http://localhost:8000/docs**; port 8000 does not serve a separate frontend.

For frontend development with Vite and the Express API server:

```bash
npm run dev
```

This starts Express on port 3001 and Vite on port 5173; Vite proxies `/api/*` requests to Express.

To run both services in containers:

```bash
docker compose up --build
```

Then open **http://localhost:3001**. Docker Compose exposes the React + Express application on port 3001 and keeps FastAPI on the internal container network at port 8000.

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

## Editor features and their honest limits

The Humaniser Editor mirrors the workflow of commercial humanisers: select a sentence, act on it, and watch the score card and explanations update. What differs is the claim being made.

| Action | What actually happens |
| --- | --- |
| Improve | Runs the coach loop on the selected sentence, shows the stop reason and the local before/after score |
| Rewrite / Shorten | One deterministic pass through the shared rewrite engine at maximum intensity |
| Continue writing | Returns three sentence openers, a scaffold, and a list of the evidence the draft is missing (no number, no named source, no example). The editor action remains a scaffold; optional local generative rewriting is available separately in the AI Writing Studio |
| Cite | Wraps the sentence as a quotation and adds an `(Author, Year, p. __)` placeholder, because rewriting a quote changes what someone said |
| Check plagiarism | 8-gram overlap against the sources you supply, with excerpts and a word count for the longest run. It does not search the web and is not a plagiarism database |

The score card reports the detector's own output, including its uncertainty band, and the three-way split is that detector's estimate — not a target to be gamed. The findings panel is written as editing guidance and never promises a score.

## AI detection: honest scope

The default detector is an **interpretable heuristic** based on published linguistic signals: sentence-length distribution, function-word ratio, word-length profile, self-repetition, formulaic phrasing, hedging, sentence starters, nominalisation, passive voice, contractions and pronoun use. Calibration reference points come from the detector report supplied with this project.

- It does **not** claim 96.3% accuracy or any other unverified figure.
- Every report includes an uncertainty band and a confidence level.
- Short, edited, translated or highly formulaic human writing can be misclassified.
- Do not use it as sole evidence in academic misconduct, employment, legal or other high-stakes decisions.

If you have a labelled dataset, you can train and evaluate a local classifier:

```bash
python training/scripts/train_detector.py data/detection/labelled.csv \
  --text-column text --label-column label
python training/scripts/evaluate_detector.py data/detection/labelled.csv
```

The CSV needs `text` and `label` columns (`human`/`ai` or `0`/`1`). Training uses scikit-learn logistic regression over the same linguistic features and stores honest holdout metrics in `models/detection_models/metadata.json`. No transformer is required.

### Local writing tools

The **Writing Tools** workspace exposes four additional Ollama-powered tasks: grammar correction, short/medium/detailed summarisation, translation into a specified language, and context-aware continuation. These endpoints require a running local Ollama model; unlike the main rewrite endpoint, they do not silently substitute deterministic output when the model is unavailable. They are available at `POST /api/v1/tools/grammar`, `/tools/summarize`, `/tools/translate` and `/tools/continue`. Grammar correction protects selected citations and factual spans and rejects output if protected placeholders are lost. Summaries and translations are not semantically guaranteed; review them before use.

### Optional local generative writing model

Install Ollama, download a local model (for example `ollama pull qwen2.5:7b`), then enable **Use Ollama on this computer** in the AI Writing Studio. The adapter protects citations, numerical expressions, URLs, acronyms and selected named entities before inference, restores them after rewriting, and applies the existing quality checks. If a protected span or critical QA check fails, the model output is rejected and the deterministic engine is used. Inference is limited to loopback addresses; remote Ollama hosts are deliberately blocked.

See [docs/LOCAL_LLM.md](docs/LOCAL_LLM.md) for installation, model selection, API usage, privacy and troubleshooting.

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
ai_engine/             Shared writing engine, configuration, lexicon, transforms, readiness audit
detection_engine/      Features, heuristic scoring, optional classifier, reports
document_processing/   TXT/DOCX/PDF extraction, export, segmentation
backend/app/           FastAPI application
  api/v1/              Writing, local writing tools, detection, comparison, documents, history, models
  services/            Writing, detection, comparison, quality, documents, history, cache
  database/            SQLite schema, tuned connections and persistence
frontend/              Local single-page web interface (no build step); editor.js is the Humaniser Editor
training/              Lexicon, dataset and detector training scripts
scripts/               Performance benchmark (cold vs cached operations)
tests/                 Unit, integration and API tests
docs/                  Architecture and data documentation
```

## Testing

```bash
pytest
ruff check ai_engine detection_engine document_processing backend tests training
node --check frontend/app.js
node --check frontend/editor.js
```

The suite covers text utilities, mode behaviour, preservation guarantees, determinism, all ten RAID attacks, detection features and uncertainty, quality checks, lexicon construction, writing-mode evaluation, batch document processing, PDF reports, the cache (round-trip, expiry, LRU eviction, key safety), storage maintenance endpoints, memoisation equivalence, long-document index continuity, batch ordering/error isolation, **mode distinctness (every mode must produce different output)**, register vocabulary, inflection and article agreement, marker de-duplication, blocklisted learned pairs, and the full HTTP API, the readiness audit, the rewrite-and-verify coach, local originality matching with excerpt fidelity, quote detection, continuation scaffolds, hyphenated-word integrity, serial-list split safety and stacked-marker cleanup.

A reproducible before/after benchmark for the caching layer:

```bash
python scripts/bench_perf.py --chars 28000 --repeats 5
```

## Ethical use

HumaniseAI is a writing-quality and detector-robustness research tool. It is not designed to facilitate academic dishonesty, fabricated evidence, or deceptive misrepresentation of authorship. Human-Written mode improves natural expression and clarity; it does not promise undetectable output. Always review transformations, preserve citations and factual claims, and follow the policies of your institution or publisher.

## Licence

MIT for the source code. Third-party data retains its own licence as described above.

## Local paraphrasing and writing refinement

The Paraphrasing workspace includes a local-only refinement workflow with these styles:

- **Natural and authentic:** improves readability, sentence variety and flow without adding personal claims.
- **Paraphrase:** changes wording and sentence construction while retaining the source meaning.
- **Improve clarity:** reduces ambiguity and improves coherence.
- **Make concise:** removes repetition while retaining evidence and qualifications.
- **Professional / formal:** adjusts register for professional communication.
- **Academic refinement:** improves scholarly clarity while protecting citations and technical terms.
- **Plain language:** makes wording more accessible without discarding essential detail.

The workspace can also run the existing local writing-pattern analysis and display its estimated score, confidence and explanation. Detection results are probabilistic signals, not proof of authorship. A polished, repetitive or formulaic style can occur in human writing. Refinement is intended to improve communication quality; it does not promise to change or defeat any detector result.

Refinement uses the configured Ollama model on loopback and the existing protected-span mechanism. It does not send text to a hosted AI service. Review every revision for meaning, evidence, quotations and citation accuracy.


## Explainable style diagnostics and five-mode academic refinement

The Paraphrasing workspace now includes a **full style diagnostic** and a **five-version local rewrite**.

### Diagnostic report

The diagnostic reports measurable or reviewable signals for sentence complexity, clause stacking, sentence-length uniformity, long-word/jargon clustering, evidence interpretation, formal tone, formulaic academic phrasing, repeated paragraph openings, abstract-noun suffixes, function-word ratio, selected bigrams and generic context-neutral writing.

It also lists matching phrases from a transparent review lexicon, including examples such as "machine learning models", "actionable insights", "design science research", "taken together", "decision-making process", "predictive modelling" and "web-based interface". The lexicon is intentionally inspectable and can be extended as a writing-quality aid.

Stylometric observations include sentence-length statistics, estimated lexical density, long-word counts, transition density, repeated paragraph openings and qualitative notes where a reliable automatic score is not appropriate.

### Five rewrite modes

1. **Academic:** balanced journal-ready scholarly prose.
2. **Formal:** institutional and policy writing.
3. **Natural scholarly:** credible, varied PhD-level academic voice.
4. **Concise:** shorter and clearer academic prose.
5. **Expanded analytical:** deeper explanation and methodological reasoning where supported by the source.

The rewrite prompt aims for an average sentence length of approximately 17–23 words and generally fewer than 32 words per sentence. These are flexible readability targets, not hard constraints: technical meaning, quotations, evidence, citations and necessary terminology take priority.

### Important limitations

The diagnostic does not calculate an AI-authorship probability. It does not assert that flagged phrases or writing patterns prove AI authorship. Some requested observations (such as "too perfect" flow or whether facts lack interpretation) require human editorial judgement and are explicitly marked for review. The tool does not promise to lower a third-party detector score or evade detection. Use it to improve clarity, specificity, argumentation and readability, then verify the revision against the original source.

## Controlled writing-tool evaluation

Use the [writing-tool benchmark protocol](docs/WRITING_TOOL_BENCHMARK.md) to compare HumaniseAI outputs with manually supplied results from other writing tools. The benchmark runs locally, exports JSON and CSV, and separates automated descriptive metrics from human judgements of meaning, grammar, clarity and factual accuracy. It does not access QuillBot or optimise AI-detector scores.


## Automatic academic document review

The **Academic Document Scanner** workspace analyses complete TXT, DOCX and PDF assignments. It reports document structure, sentence and paragraph characteristics, repeated or formulaic wording, evidence-review prompts, and an inventory of detectable citations, quotations, acronyms, numbers and units. A separate preservation check compares original and revised text for missing or changed protected spans. These checks are transparent heuristics: they do not verify source authenticity or semantic equivalence and do not infer authorship. Researchers remain responsible for approving changes. See [docs/ACADEMIC_DOCUMENT_REVIEW.md](docs/ACADEMIC_DOCUMENT_REVIEW.md).


### Sentence-level writing review

The Humaniser Editor and Academic Document Scanner include sentence-level review cues for generic, repetitive, formulaic or dense wording. Flagged passages can be rewritten individually through the existing local refinement endpoint, previewed and applied without rewriting surrounding paragraphs. The tool refreshes its review after a change and does not optimise against AI-detector scores. See [docs/SENTENCE_LEVEL_WRITING_REVIEW.md](docs/SENTENCE_LEVEL_WRITING_REVIEW.md).

## Application architecture (React + Express + FastAPI)

The primary application UI is **Humanizer AI (React + Vite)**, built into `dist/` and served by Express:

- **Web application:** http://localhost:3001
- **Express host:** `0.0.0.0:3001`
- **FastAPI backend:** http://127.0.0.1:8000 (API only; not a user-facing frontend)
- **FastAPI API documentation:** http://127.0.0.1:8000/docs

Express serves the React production build and forwards `/api/v1/*` requests to FastAPI. Existing Humanizer AI `/api/*` routes remain on Express. The previous FastAPI-served `frontend/` UI is no longer mounted.

### Run locally

Terminal 1 — FastAPI backend:
```bash
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2 — React + Express application:
```bash
npm install
npm run build
npm start
```

Open **http://localhost:3001**. For frontend development, use `npm run dev`; Vite runs on port 5173 and proxies API requests to Express on port 3001.

Set `FASTAPI_URL` when Express and FastAPI run on different hosts. Do not expose FastAPI publicly when Express is the intended application entry point.

### Docker

```bash
docker compose up --build
```

The compose configuration exposes only React + Express on port 3001. FastAPI remains on the internal Docker network at port 8000.
