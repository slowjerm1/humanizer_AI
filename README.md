# Humanizer AI

A local-first writing workspace: check text for AI-sounding sentences, rewrite the ones you choose, fix grammar, paraphrase, and work on academic documents. It runs on your own computer with a built-in rule-based writer. Connecting a language model is optional.

![AI Detector with AI-like sentences highlighted in red and two of them selected](docs/images/03-ai-detector.png)

**Contents:** [Screenshots](#screenshots) · [Features](#features) · [Quick start](#quick-start) · [Using the AI Detector](#using-the-ai-detector) · [Checking grammar](#checking-grammar) · [Paraphrasing](#paraphrasing) · [Language models](#language-models) · [Training](#dataset-and-model-training) · [API](#api-endpoints) · [Privacy](#data-and-privacy) · [Development](#development)

## Screenshots

| | |
|---|---|
| **Rewrite selected sentences**<br>![Before and after text for each rewritten sentence, with scores and an Undo button](docs/images/10-detector-rewrite.png) | **Paraphraser**<br>![Original and paraphrased text side by side with the changed words highlighted](docs/images/02-paraphrase-result.png) |
| **Grammar Checker**<br>![Text with mistakes underlined by type, a score, and a suggested fix for each one](docs/images/12-grammar-checker.png) | **Writing Assistant**<br>![Scores for correctness, clarity, concision and variety, followed by a list of what to improve](docs/images/14-writing-assistant.png) |
| **Summarizer**<br>![A three-sentence summary with its length and key terms](docs/images/13-summarizer.png) | **Compare Modes**<br>![The same text rewritten in Standard, Fluency, Formal and Creative modes](docs/images/17-compare-modes.png) |
| **Academic Studio**<br>![Academic Studio with a writing task and its generated result](docs/images/05-academic-studio.png) | **Operations**<br>![Operations page listing recent runs, engines and timings](docs/images/11-operations.png) |
| **Choosing a model**<br>![Model picker listing the built-in engine, local Ollama models and a cloud provider](docs/images/08-model-training.png) | |

## Features

| Tool | What it does |
|---|---|
| **Paraphraser** | Rewrites text in 13 modes and highlights every change. Click a word to swap it or bring the original back, freeze words you want kept, and compare four modes side by side |
| **AI Detector** | Scores the text, marks AI-like sentences in red, and rewrites the ones you select |
| **Humanizer Flow** | Rewrites a whole draft, tests each change against the built-in detector, and returns the version with the lowest score |
| **Academic Studio** | Proofreading, outlines, abstracts, research questions, critique, citation checks, document library and readability figures |
| **Writing Assistant** | Scores correctness, clarity, concision and variety for general, academic or business readers, then lists what to improve, most useful first |
| **Grammar Checker** | Finds spelling, grammar, word-choice, punctuation and style problems, explains each one, and fixes them one at a time or all at once. Works offline |
| **Summarizer** | Short, medium or detailed summaries made of sentences from your text, with key terms and an optional topic to focus on |
| **Plagiarism Checker** | Compares a draft with a source you provide; it does not search the internet |
| **Citation Generator** | Harvard, APA 7, MLA 9, Chicago, IEEE and Vancouver references from details you enter |
| **Translator** | Translates between languages; needs Ollama |
| **Operations** | Run history, evaluations, model registry and background jobs |

**Document upload.** Every writing tool opens Word (`.doc`, `.docx`), PDF, `.txt` and `.md` files, up to 25 MB by default. Academic Studio can also import several files at once and export to TXT, DOCX or PDF. Very old Word files (Word 95 and earlier) must be saved as `.docx` first. Scanned PDFs need the [OCR extra](#optional-extras).

## Quick start

You need Node.js 22+ and Python 3.10+. Ollama is optional.

```bash
git clone https://github.com/slowjerm1/humanizer_AI.git
cd humanizer_AI
```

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

Run this again after pulling an update, because new versions can need new packages.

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
- Express (Translator and local dataset): http://127.0.0.1:3001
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

### Optional extras

Add any of these to the install command, for example `pip install -e ".[dev,ml,ocr]"`.

| Extra | Adds |
|---|---|
| `ocr` | Text from scanned PDFs; also needs Tesseract and Poppler installed on your computer |
| `semantic` | Checks that a rewrite keeps its meaning |
| `grammar` | LanguageTool rules for Humanizer Flow and `/quality/grammar`; needs Java. The built-in checker is used without it |
| `hf` | A second, independent detector and GPT-2 perplexity in the AI Detector. Downloads about 1.5 GB of models once; needs about 1 GB of free memory |
| `agents` | CrewAI writer that uses your local Ollama model |
| `mcp` | MCP server, started with `humaniseai-mcp` |

## Using the AI Detector

1. Paste text or choose **Upload Doc**, then press **Detect AI**. AI-like sentences turn red; darker red means more AI-like.
2. Click a red sentence to select it, drag across several, or choose **Select all**.
3. Pick a style (Academic, Human-written, Formal, Simple or Informal) and press **Rewrite**.
4. Check each before-and-after pair. **Undo** restores the previous text.

Each selected sentence is retried until its own score reads as human. Text you did not select, citations and numbers are left alone. If a sentence cannot be improved enough, the app says so.

### What the score means

Two models that ship with the app give the score, offline. On 5,590 test texts they had not seen, they classified **82.2%** correctly, wrongly flagged **1.0%** of human texts and missed **32%** of AI texts. A low score is therefore not proof that a person wrote the text.

- **Sentence colours** come from simple style signals, not from these models, so they can disagree with the overall score.
- **Small edits rarely change the overall score.** In a trial with 15 AI texts, the built-in writer lowered it from 91 to 90 on average.
- **Other tools** such as Turnitin and GPTZero can score the same text differently.

[How the detector works](docs/DETECTION.md) has the results for each AI model, the memory needed and how to use your own model.

## Checking grammar

Open **Grammar Checker**, paste or upload text, and press **Check Grammar**. Problems are underlined by type, and each has a short explanation.

- **Fix one:** press a suggested correction.
- **Fix All:** applies the corrections the checker is confident about. The rest stay listed for you to decide. **Undo** brings your text back.
- **Spelling:** choose British, American, or accept both.
- **Ignore word:** keeps a name or technical term from being flagged again in this browser.
- **Style tips:** turn these off to see mistakes only.

The checker uses a dictionary and written rules, not a language model. It catches common slips such as "recieve", "their is", "she have went" and "should of", but it misses mistakes that depend on meaning. It does not flag an unknown word when it has no correction to suggest.

## Paraphrasing

Pick a mode, set **Synonyms** from fewer to more, and press **Paraphrase**. Coloured words were changed. Click one to restore the original or try another wording, or click a dotted word to change it yourself. **Freeze Words** protects terms that must not change.

The built-in writer only swaps a phrase where the words around it make the swap safe, so some sentences stay as they are. **Journal** and **Critical Literature Review** make very few changes on purpose. Read the result before you use it.

## Architecture

| Layer | Technology | Responsibility |
|---|---|---|
| User interface | React 19, TypeScript, Vite | Single editor and tools workspace |
| Small Node API | Node.js, Express | Translator, local dataset and Ollama status |
| Python intelligence API | FastAPI, Uvicorn | Writing engine, grammar checking, summaries, writing review, AI detection, document processing, quality checks, history, model status and training |
| Local language model | Ollama (optional) | Local LLM rewriting through the Python adapter |
| Detector training | scikit-learn, joblib | Train and evaluate a local classifier from labelled human/AI examples |
| Local persistence | JSONL, CSV, SQLite and local files | Training examples, model artefacts, history, documents and cache |

The browser talks to Vite on port **5173**. Vite proxies `/api/v1/*` routes to FastAPI on **8000** and the other `/api/*` routes to Express on **3001**. FastAPI is API-only; it does not serve a second website.

## Language models

The built-in writer needs no model or internet connection. It works from hand-checked word and phrase rules, so the sentences keep their shape and the text still needs your own voice. Always read the result. A language model gives more natural rewrites.

**Rewrite to Humanize** tries the rules one at a time and keeps those that lower the built-in detector's score. On 112 AI-written texts kept out of the tuning, the average score fell from 88.8% to 71.6%; 43 ended below 70% and 14 below 45%. Results vary a lot: abstracts fell to 48%, GPT-4o texts only to 86%. This is one detector's opinion. Other detectors were not tested and can disagree. Details are in [docs/DETECTION.md](docs/DETECTION.md#rewriting-against-the-detector).

Copy `.env.example` to `.env`, set what you need, and restart the app. Choose the model from the button at the top of the page.

### Ollama (local)

[Install Ollama](https://ollama.com) and pull a model your computer can run:

```bash
ollama pull qwen2.5:7b
```

```env
# Python writing API
HUMANISEAI_OLLAMA_HOST=http://127.0.0.1:11434
HUMANISEAI_OLLAMA_MODEL=qwen2.5:7b

# Express routes, including the Translator
OLLAMA_URL=http://127.0.0.1:11434/api/generate
OLLAMA_MODEL=qwen2.5:7b
```

When Ollama is running, the Python writing API uses it by default and falls back to the built-in writer if it stops responding. Set `HUMANISEAI_PREFER_LOCAL_LLM=0` to use the built-in writer unless a request asks for Ollama. See [docs/LOCAL_LLM.md](docs/LOCAL_LLM.md) for more on choosing models.

### Cloud providers (optional)

Add `GROQ_API_KEY`, `OPENROUTER_API_KEY` or `GEMINI_API_KEY` to `.env` to use a hosted model. **The text you rewrite is then sent to that provider.** A cloud model is only used when you select one. If the one you select fails, the app tries your other configured cloud providers before Ollama.

## Dataset and model training

Open the **Ollama & Local Dataset Training** modal from the React interface. The Python AI training workspace is embedded in that same modal.

### Detector dataset

Each labelled example contains:

- `text`: the text to classify;
- `label`: `human` or `ai`.

You can add examples manually or import a CSV with at least `text,label` columns. Optional `input,output` columns create instruction/response pairs for the second workflow. Labels should be verified and representative; do not label text based on detector predictions alone.

A classifier you train here replaces the built-in word-pattern model, and with few examples it will normally be weaker. Delete `models/detection_models/model.joblib` to go back.

The detector training action requires at least **20 examples**, including at least **10 human and 10 AI** examples. It uses a stratified holdout split and logistic regression over interpretable linguistic features. The API returns accuracy, precision, recall, F1 and ROC-AUC for that holdout. These are internal evaluation metrics, not a guarantee of performance on new domains. Validate with an independent dataset before operational use.

Training artefacts are written locally under `models/detection_models/`. The examples are stored under `data/training/examples.jsonl`.

### Ollama fine-tuning dataset

For each training pair, provide:

- `input`: the instruction or source text given to the model;
- `output`: the reviewed target response.

Use **Export Ollama JSONL** to download chat-format records containing user and assistant messages. This prepares data for a compatible local fine-tuning or adapter-training toolchain. **Ollama itself does not train model weights from this JSONL file.** Use a separate training runtime that supports the chosen base model (for example, a compatible LoRA/QLoRA workflow), validate and convert the resulting model to a format supported by Ollama, then register it with Ollama. The exported data stays local unless you choose to move it.

## API endpoints

These are the main routes. All Python routes are prefixed with `/api/v1`.

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | FastAPI health check |
| `GET /api/v1/models/status` | Writer, detector, Ollama and storage/model status |
| `POST /api/v1/humanize` | Human-Written mode |
| `POST /api/v1/paraphrase` | Python paraphrasing |
| `POST /api/v1/paraphrase/interactive` | Paraphrase with each change marked, its original and other wordings |
| `POST /api/v1/paraphrase/compare` | The same text in four modes |
| `POST /api/v1/grammar/check` | Grammar, spelling and style problems with positions and corrections |
| `POST /api/v1/summarize` | Summary by length, with an optional focus |
| `POST /api/v1/writing/review` | Scores and suggestions for a chosen audience |
| `POST /api/v1/detect` | Text detection, with a score for each sentence |
| `POST /api/v1/rewrite/sections` | Rewrite only the chosen sentences until their sentence scores read as human |
| `POST /api/v1/documents/extract` | Return a document's text without storing it |
| `POST /api/v1/documents/upload` | Upload and extract a document |
| `GET /api/v1/documents` | List saved research documents |
| `GET /api/v1/documents/{document_id}` | Retrieve extracted document text |
| `GET /api/v1/documents/{document_id}/export?format=docx` | Export a saved document (txt, docx or pdf) |
| `GET /api/v1/history?kind=writing` | List recent writing sessions |
| `GET /api/v1/history/writing/{session_id}` | Restore a saved writing session |
| `GET /api/v1/training/dataset` | Dataset counts and model status |
| `GET /api/v1/training/dataset/examples` | Recent dataset examples |
| `POST /api/v1/training/dataset/examples` | Add a labelled example and optional pair |
| `POST /api/v1/training/dataset/import` | Import labelled CSV |
| `POST /api/v1/training/dataset/train-detector` | Train the local classifier |
| `GET /api/v1/training/dataset/export/ollama` | Download chat-format JSONL |

For example, to rewrite the first sentence of a text (sentences are numbered from 0, in the order `/detect` returns them):

```bash
curl http://127.0.0.1:8000/api/v1/rewrite/sections \
  -H "Content-Type: application/json" \
  -d '{"text": "Furthermore, modern technology plays a crucial role in contemporary society.", "sentences": [0], "mode": "academic"}'
```

The full list, with request formats, is at `http://127.0.0.1:8000/docs`.

## Data and privacy

The default configuration stores training data in `data/training/`, trained detector artefacts in `models/detection_models/`, application records and documents in `storage/`, and the existing JavaScript dataset in `server/dataset.json`. `data/`, `models/` and `storage/` are excluded from Git, but `server/dataset.json` is not, so check it before committing. Back these files up separately if you need to preserve local training work.

The app is local-first: with the default settings, your text stays on your computer. These options use the internet:

- **A cloud model:** the text you rewrite goes to that provider.
- **The `hf` extra:** models are downloaded from Hugging Face. Your text is not sent.
- **`GPTZERO_API_KEY` or `SAPLING_API_KEY`:** once a key is set, every check in the AI Detector also sends the text to that service.

The detector provides an estimate of linguistic patterns, not proof of authorship. Do not use detector output as the sole basis for academic misconduct, employment, legal or other high-stakes decisions.

## Project structure

```text
src/                     React application
server/index.js          Express API for the Translator and local dataset
backend/app/             FastAPI routes, schemas and services
ai_engine/               Writing engine, grammar checker, summarizer, word lists and model adapters
detection_engine/        AI detector
document_processing/     Word, PDF and text reading, OCR and export
training/scripts/        Dataset and model utilities
tests/                   Python tests
docs/                    Guides and screenshots
data/ models/ storage/   Created when the app runs; ignored by Git
```

More detail: [architecture](docs/ARCHITECTURE.md), [detector](docs/DETECTION.md), [data](docs/DATA.md), [local models](docs/LOCAL_LLM.md).

## Development

```bash
pytest               # Python tests
npm run build        # type check and production build
```

GitHub Actions runs both on every pull request to `main`.

The command line works without the web app:

```bash
humaniseai write draft.txt --mode academic
humaniseai detect draft.txt
```

## Responsible use

Humanizer AI is an editing and analysis assistant. It cannot reliably determine who authored a text. Detector scores can be wrong, especially for short, edited, translated or formulaic writing. Preserve source meaning, citations, factual claims and the user's own judgement when editing. Dataset labels and model evaluation should be reviewed for quality, balance, licensing and representativeness.

## License

[MIT](LICENSE)
