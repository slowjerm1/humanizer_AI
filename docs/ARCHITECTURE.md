# HumaniseAI architecture

## Overview

HumaniseAI is a **modular monolith**. The web interface, API, writing engine, detection engine, document processor and SQLite database run in one local process. Modules have explicit boundaries so they can evolve independently.

```text
Browser (frontend/)  ─┐
CLI (humaniseai)     ─┼─> FastAPI (backend/app/main.py)
                      │      ├─ api/v1            HTTP routing and validation
                      │      ├─ services          Application use-cases
                      │      ├─ database          SQLite persistence
                      │      └─ core              Settings
                      ├─> ai_engine              Writing and robustness
                      ├─> detection_engine       Features, scoring, reports
                      └─> document_processing    Extraction, export, segmentation
```

## Design decisions

### 1. Modes are configuration, not models

A `WritingConfig` contains the mode, intensity, writing level, tone, language convention and preservation flags. `MODE_PROFILES` maps each mode to transformation rates. The same `WritingEngine` executes every mode.

This means:

- `/humanize`, `/academic`, `/paraphrase` and `/write` share one service path.
- Adding a deterministic mode is a data change, not a new service.
- The optional Ollama adapter implements the same `process(text, config)` contract and is selected by the request flag.

### 2. Local-only model boundary

The deterministic writing engine remains the default and requires no model runtime. An optional Ollama adapter provides context-aware local inference. Its host validator permits only localhost and loopback IP addresses; hosted model providers and remote Ollama endpoints are not supported. The adapter protects selected citations, numbers, URLs, email addresses, code, acronyms and multi-word names before inference. It restores placeholders only when each appears exactly once. Critical quality-check failures reject the model output and invoke the deterministic fallback.

The built-in writing engine is deterministic and data-driven:

- **Phrase simplification** — curated formulaic-to-natural mappings.
- **Lexical substitution** — weighted substitutions learned from ASSET human rewrites.
- **Sentence splitting** — rule-based splitting at semicolons and coordinating conjunctions.
- **Contractions, spelling, transitions, framing** — deterministic transforms.
- **Protection layer** — citations, acronyms, numeric expressions, proper names and structure are masked before transformation and restored afterwards.

Every transform is seeded (`seed:transform-name`), so a saved configuration reproduces the same output.

### 3. Detection is independent and honest

Detection never participates in writing. It extracts linguistic features, computes an interpretable heuristic score, and reports uncertainty. An optional scikit-learn classifier can replace the heuristic when the user supplies labelled data; the same feature extractor is used for training and inference, avoiding training/serving skew.

The report explicitly states that results are probabilistic and not proof of authorship.

### 4. Quality assurance flags, it does not silently correct

The quality engine compares original and revised text across citations, numbers, entities, terminology, structure, readability, repetition, grammar and completeness. Warnings are evidence for human review, not automatic verdicts.

### 5. Local persistence and privacy

SQLite stores metadata and session text. Uploaded document text is stored under `storage/documents`, separate from metadata. Reports are written to `storage/reports`. All directories are Git-ignored and can be deleted by the user.

## Request flow: Human-Written mode

```text
POST /api/v1/humanize
  └─ human_written_service.humanize
      └─ writing_service.write
          ├─ WritingConfig validation
          ├─ WritingEngine.process
          │    ├─ mask protected spans
          │    ├─ apply mode-profile transforms
          │    └─ restore protected spans
          ├─ quality_check(original, revised)
          └─ history_service.save_writing_session
```

## Request flow: detection

```text
POST /api/v1/detect
  └─ detection_service.analyse
      ├─ DetectionService.analyse
      │    ├─ feature extraction
      │    ├─ heuristic or trained score
      │    ├─ sentence/paragraph analysis
      │    └─ uncertainty + explanations
      ├─ save HTML/JSON report
      └─ persist detection session + sentence analysis
```

## API surface

The v1 API is documented at `/docs`. It includes:

- Writing: `/write`, `/humanize`, `/paraphrase`, `/academic`, `/evaluate/writing`
- Local writing tools: `/tools/grammar`, `/tools/summarize`, `/tools/translate`, `/tools/continue`
- Detection: `/detect`, `/detect/document`, `/detect/report/{id}`, `/detect/report/{id}/html`, `/detect/report/{id}/pdf`
- Comparison: `/compare`, `/quality/check`
- Documents: upload, batch upload/extract/rewrite, list, retrieve, rewrite, export, delete
- History: list, retrieve, delete, dashboard
- Configuration: `/config`, `/modes`, custom styles
- Models: status, reload, train detector
- Robustness: attacks, single attack, full evaluation

## Extensibility

- **Local open-weight model**: the Ollama adapter implements `process(text, config)` and is registered in `model_service`. The deterministic engine remains the fallback.
- **Local writing utilities**: grammar correction, summarisation, translation and continuation share the loopback-only Ollama adapter through `local_writing_tools`; these task endpoints return a clear service-unavailable error rather than silently pretending to use AI when Ollama is offline.
- **New writing mode**: add a `ModeProfile` and enum value.
- **New detector features**: extend `FeatureSet`; retrain the classifier.
- **New document formats**: add an extractor/exporter and register the extension.
- **OCR**: optional local Tesseract support is isolated in `document_processing/ocr.py`; it is disabled unless the binary and Python packages are present.
- **New robustness attacks**: add a `Transform` and register it in `RAID_RATES`.

## Non-functional properties

- **Reproducibility**: seeded transforms and saved configurations.
- **Auditability**: change logs per transformation, quality reports, model metadata.
- **Privacy**: no telemetry, no external calls during normal operation.
- **Reliability**: optional dependencies fail with clear messages.
- **Testability**: pure engine functions plus API integration tests.