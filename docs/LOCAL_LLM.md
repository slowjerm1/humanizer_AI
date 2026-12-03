# Local AI writing engine (Ollama)

HumaniseAI supports two writing engines:

1. **Built-in deterministic engine** — always available, offline, reproducible and dependency-light.
2. **Optional local LLM through Ollama** — provides context-aware rewriting using an open-weight model running on the same computer.

HumaniseAI does not include hosted model providers. Local-model inference is restricted to loopback addresses (localhost, 127.0.0.1 or ::1). Remote Ollama hosts, cloud APIs and third-party inference endpoints are rejected by the adapter.

## 1. Install a local model runtime

Install Ollama from [ollama.com](https://ollama.com), then open a terminal:

```bash
ollama pull qwen2.5:7b
ollama serve
```

The 7B model is a practical starting point for machines with limited memory. Larger models may improve writing quality but require more RAM/VRAM. Use `ollama list` to see installed models.

The default model name is `qwen2.5:14b`. Set the default to a model that is actually installed:

```bash
# Linux / macOS
export HUMANISEAI_OLLAMA_MODEL=qwen2.5:7b

# Windows PowerShell
$env:HUMANISEAI_OLLAMA_MODEL = "qwen2.5:7b"
```

Optional host configuration must remain local:

```bash
HUMANISEAI_OLLAMA_HOST=http://127.0.0.1:11434
HUMANISEAI_OLLAMA_MODEL=qwen2.5:7b
```

Do not expose Ollama's port to the public internet or configure a LAN address. The application intentionally refuses non-loopback hosts.

## 2. Enable local AI in the web app

1. Start Ollama and confirm the selected model appears in `ollama list`.
2. Start HumaniseAI using the normal project instructions.
3. Open **AI Writing Studio**.
4. Under **Local AI model (optional)**, enable **Use Ollama on this computer**.
5. Enter the exact installed model name, such as `qwen2.5:7b`.
6. Select the writing mode and preservation options, then transform the text.

If Ollama is stopped, the selected model is missing or the local request fails, HumaniseAI falls back to the deterministic writer and includes a warning in the response.

## 3. API example

```json
{
  "text": "Paste the draft to improve.",
  "mode": "academic",
  "rewrite_level": "balanced",
  "preserve_meaning": true,
  "preserve_citations": true,
  "preserve_structure": true,
  "preserve_technical_terms": true,
  "use_local_llm": true,
  "llm_model": "qwen2.5:7b"
}
```

The request is sent to the configured local Ollama service only. The default `use_local_llm` value remains `false`, preserving the original deterministic behaviour for existing users and integrations.

## 4. Preservation and quality controls

Before inference, the adapter masks selected protected spans:

- URLs and email addresses
- inline code
- citation markers (when citation preservation is enabled)
- numeric expressions, percentages, dates and common units
- acronyms and multi-word capitalised names (when technical-term preservation is enabled)

The model is instructed to return every protected placeholder exactly once. Missing or duplicated placeholders cause the output to be rejected. After inference, the normal HumaniseAI quality checks inspect citations, numbers, named entities, terminology, structure, completeness, readability, repetition and basic grammar.

If a preservation check fails, the local-model result is rejected and the built-in deterministic writer is used instead. The response includes a warning explaining the fallback. These checks reduce common rewriting risks but cannot prove semantic equivalence or factual correctness; review important text before use.

## 5. Privacy and security

- The local adapter accepts only loopback hosts.
- No prompt is sent to a cloud LLM provider.
- The deterministic engine remains available without Ollama.
- Local-model output is not cached by default.
- Writing history and document storage follow the application's local storage settings.
- Do not expose Ollama's local HTTP service to untrusted networks.

Local inference still uses your computer's resources. Model downloads require an internet connection, but ordinary inference does not.

## 6. Troubleshooting

| Symptom | Action |
|---|---|
| Local model unavailable | Start Ollama and check `ollama list`. |
| Requested model not installed | Run `ollama pull MODEL_NAME` and use the exact model tag. |
| Request falls back to deterministic | Check the application warning and Ollama logs; verify the model has enough memory. |
| Host rejected | Use `http://127.0.0.1:11434` or `http://localhost:11434`; remote hosts are deliberately disabled. |
| Slow response | Try a smaller model, reduce input length or use the deterministic engine. |

## 7. Quality expectations

A local LLM can improve contextual rewriting compared with fixed lexical substitutions, but output quality depends on model size, quantisation, prompt, hardware and source text. HumaniseAI does not claim to outperform QuillBot or any other commercial product without controlled comparative evaluation. AI-detection scores are not used as a target or proof of human authorship.


## 8. Local writing tools

The web interface includes a **Writing Tools** workspace with four tasks. All use the same loopback-only Ollama adapter and the configured local model.

| Tool | Endpoint | Behaviour |
|---|---|---|
| Grammar correction | `POST /api/v1/tools/grammar` | Corrects grammar, spelling and punctuation while protecting selected citations, numbers, URLs, email addresses, inline code and technical terms. A missing or duplicated protected token rejects the output. |
| Summarisation | `POST /api/v1/tools/summarize` | Supports `short`, `medium` and `detailed` output lengths. |
| Translation | `POST /api/v1/tools/translate` | Translates into the requested language and asks the model to retain tone, paragraphs, figures and terminology. |
| Continuation | `POST /api/v1/tools/continue` | Produces one short continuation using the draft and optional additional context. The prompt forbids invented evidence and requests explicit placeholders where support is missing. |

Example requests:

```json
{ "text": "The results was significant.", "llm_model": "qwen2.5:7b" }
```

```json
{ "text": "Long report text...", "length": "detailed", "llm_model": "qwen2.5:7b" }
```

```json
{ "text": "Good morning.", "target_language": "French", "llm_model": "qwen2.5:7b" }
```

```json
{ "text": "The study examined three outcomes.", "context": "The sample contained 40 participants.", "llm_model": "qwen2.5:7b" }
```

These utilities return HTTP 503 if the local model is unavailable. They do not call hosted services or fabricate a deterministic substitute. Summaries can omit details, translations can be imperfect, and continuation text can contain unsupported statements despite prompt safeguards. Human review remains necessary, especially for academic, technical, legal or high-stakes writing.
