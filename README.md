# Humanizer AI

A local-first writing and text-intelligence application with **one React interface** and two API services. React/Vite is the only frontend. Express continues to serve the existing JavaScript features, while FastAPI provides the Python writing, detection, document, model and dataset-training capabilities.

## Architecture

| Layer | Technology | Responsibility |
|---|---|---|
| User interface | React 19, TypeScript, Vite | Single editor and tools workspace |
| Existing application API | Node.js, Express | Existing paraphraser, grammar, detector, history, dataset and compatibility endpoints |
| Python intelligence API | FastAPI, Uvicorn | Writing engine, AI detection, document processing, quality checks, history, model status and training |
| Local language model | Ollama (optional) | Local LLM rewriting through the Python adapter |
| Detector training | scikit-learn, joblib | Train and evaluate a local classifier from labelled human/AI examples |
| Local persistence | JSONL, CSV, SQLite and local files | Training examples, model artefacts, history, documents and cache |

The browser talks to Vite on port **5173**. Vite proxies existing `/api/*` routes to Express on **3001** and `/api/v1/*` routes to FastAPI on **8000**. FastAPI is API-only; it does not serve a second website.

## Features

- React writing workspace with paraphrasing modes, sentence/token highlights, grammar checks, summarisation, AI-likeness analysis and writing assistance.\n- Academic Studio with academic proofreading, expansion, shortening, abstract drafting, outline generation, research-question development, methodology critique, critical-analysis improvement, coherence editing and conclusion drafting.\n- Research document library with TXT/Markdown/DOC/DOCX/PDF import, extracted-text editing, document history, restore, and TXT/DOCX/PDF export where the relevant exporter is installed.\n- Multi-style reference drafting for Harvard, APA 7, MLA 9, Chicago, IEEE and Vancouver, plus a citation-presence audit against a supplied draft and reference list.\n- Recent writing-session history and restore controls in the Academic Studio.\n- Batch document import for extracting or rewriting multiple uploaded files.\n- Local writing analytics: word/character/sentence/paragraph counts, estimated reading time and approximate Flesch Reading Ease.\n- Draft comparison with word-count and unique-word change indicators, plus browser-local draft save/restore.
- Python writing modes: Human-Written, Academic, Formal, Simple, Flowing, Informal, Expand, Shorten and Paraphrase.
- Independent detector with sentence/paragraph analysis, explanations, reports and an optional locally trained classifier.
- Document extraction and batch processing for supported TXT, Markdown, Word (DOC and DOCX) and PDF files; optional local OCR.
- Quality and readiness audits, comparison, writing evaluation, history, custom styles and defensive robustness evaluation.
- Optional Ollama connection for private, local LLM rewriting.
- Integrated training workspace inside the existing React model/dataset modal:
  - Add labelled human-written and AI-generated examples.
  - Import labelled CSV files.
  - Inspect recent dataset examples and class counts.
  - Train the local detector and view holdout metrics.
  - Add instruction/response pairs and export them as JSONL for a compatible fine-tuning pipeline.

## Quick start

Requirements: Node.js 22+, Python 3.10+, and (optionally) Ollama.

### 1. Install Python dependencies

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,ml]"
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,ml]"
```

The `ml` extra installs scikit-learn and joblib for detector training. Core API and writing features use the base project dependencies.

### 2. Install JavaScript dependencies

```bash
npm install
```

### 3. Start the whole application

With the Python virtual environment activated:

```bash
npm run dev
```

This starts:
- React/Vite: http://localhost:5173
- Express compatibility API: http://127.0.0.1:3001
- FastAPI: http://127.0.0.1:8000
- FastAPI OpenAPI docs: http://127.0.0.1:8000/docs

Open **http://localhost:5173**. Do not open the FastAPI port as a separate frontend.

To run services individually:

```bash
npm run server   # Express only
npm run api      # FastAPI only
npm run build    # TypeScript check + production Vite build
npm run preview  # Preview the production frontend
```

## Ollama setup

Install Ollama separately and pull a model supported by your machine. For example:

```bash
ollama pull qwen2.5:7b
```

Copy `.env.example` to `.env`. FastAPI loads these Python settings automatically through `python-dotenv`:

```env
HUMANISEAI_OLLAMA_HOST=http://127.0.0.1:11434
HUMANISEAI_OLLAMA_MODEL=qwen2.5:7b
```

The Python writing API uses the deterministic local engine by default. Requests can opt into Ollama with `use_local_llm: true`; if Ollama is unavailable, the service falls back to the deterministic engine and reports that fallback. No hosted LLM API is required.

## Dataset and model training

Open the **Ollama & Local Dataset Training** modal from the React interface. The Python AI training workspace is embedded in that same modal.

### Detector dataset

Each labelled example contains:
- `text`: the text to classify;
- `label`: `human` or `ai`.

You can add examples manually or import a CSV with at least `text,label` columns. Optional `input,output` columns create instruction/response pairs for the second workflow. Labels should be verified and representative; do not label text based on detector predictions alone.

The detector training action requires at least **20 examples**, including at least **10 human and 10 AI** examples. It uses a stratified holdout split and logistic regression over interpretable linguistic features. The API returns accuracy, precision, recall, F1 and ROC-AUC for that holdout. These are internal evaluation metrics, not a guarantee of performance on new domains. Validate with an independent dataset before operational use.

Training artefacts are written locally under `models/detection_models/`. The examples are stored under `data/training/examples.jsonl`.

### Ollama fine-tuning dataset

For each training pair, provide:
- `input`: the instruction or source text given to the model;
- `output`: the reviewed target response.

Use **Export Ollama JSONL** to download chat-format records containing user and assistant messages. This prepares data for a compatible local fine-tuning or adapter-training toolchain. **Ollama itself does not train model weights from this JSONL file.** Use a separate training runtime that supports the chosen base model (for example, a compatible LoRA/QLoRA workflow), validate and convert the resulting model to a format supported by Ollama, then register it with Ollama. The exported data stays local unless you choose to move it.

### API endpoints

All Python routes are prefixed with `/api/v1`.

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | FastAPI health check |
| `GET /api/v1/models/status` | Writer, detector, Ollama and storage/model status |
| `POST /api/v1/humanize` | Human-Written mode |
| `POST /api/v1/paraphrase` | Python paraphrasing |
| `POST /api/v1/detect` | Text detection |
| `POST /api/v1/documents/extract` | Return a document's text without storing it |
| `POST /api/v1/documents/upload` | Upload and extract a document |\n| `GET /api/v1/documents` | List saved research documents |\n| `GET /api/v1/documents/{document_id}` | Retrieve extracted document text |\n| `GET /api/v1/documents/{document_id}/export?format=docx` | Export a saved document (txt, docx or pdf) |\n| `GET /api/v1/history?kind=writing` | List recent writing sessions |\n| `GET /api/v1/history/writing/{session_id}` | Restore a saved writing session |
| `GET /api/v1/training/dataset` | Dataset counts and model status |
| `GET /api/v1/training/dataset/examples` | Recent dataset examples |
| `POST /api/v1/training/dataset/examples` | Add a labelled example and optional pair |
| `POST /api/v1/training/dataset/import` | Import labelled CSV |
| `POST /api/v1/training/dataset/train-detector` | Train the local classifier |
| `GET /api/v1/training/dataset/export/ollama` | Download chat-format JSONL |

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Data and privacy

The default configuration stores training data in `data/training/`, trained detector artefacts in `models/detection_models/`, application records and documents in `storage/`, and the existing JavaScript dataset in `server/dataset.json`. These generated paths are excluded from Git. Back them up separately if you need to preserve local training work.

The app is local-first. Ollama runs on the local machine. The detector provides an estimate of linguistic patterns, not proof of authorship. Do not use detector output as the sole basis for academic misconduct, employment, legal or other high-stakes decisions.

## Project structure

```text
src/                         React application and components
  components/TrainingWorkbench.tsx
server/index.js              Express compatibility API
backend/app/                 FastAPI application, routes, schemas and services
ai_engine/                   Python writing engine and Ollama adapter
detection_engine/             Heuristic and trainable detector
document_processing/          Document extraction and OCR
training/scripts/              Dataset and model utilities
data/                         Local datasets (generated; ignored by Git)
models/                       Local model artefacts (generated; ignored by Git)
storage/                      SQLite, documents, reports and cache
index.html                    Vite React entry point
vite.config.ts                Frontend dev server and API proxies
package.json                  Node scripts and dependencies
pyproject.toml                Python package and dependencies
```

## Responsible use

Humanizer AI is an editing and analysis assistant. It cannot reliably determine who authored a text. Detector scores can be wrong, especially for short, edited, translated or formulaic writing. Preserve source meaning, citations, factual claims and the user's own judgement when editing. Dataset labels and model evaluation should be reviewed for quality, balance, licensing and representativeness.
