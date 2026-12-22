# Optional Local LLM (Ollama)

HumaniseAI is designed to work fully offline with a deterministic engine.
An optional **local** open-weight model can be used for deeper paraphrasing
and more natural academic / human-written output.

This guide covers local models only. Cloud providers are separate, need an API
key, and are used only when you select one; see the main README.

## Requirements

1. Install [Ollama](https://ollama.com).
2. Pull a writing-capable model, for example:

```bash
ollama pull qwen2.5:14b
# or smaller: ollama pull qwen2.5:7b
# or larger:  ollama pull qwen2.5:32b
```

3. Make sure Ollama is running (`ollama serve` or the desktop app).

## Configuration

Environment variables (also in `.env.example`):

```bash
HUMANISEAI_OLLAMA_HOST=http://127.0.0.1:11434
HUMANISEAI_OLLAMA_MODEL=qwen2.5:14b
```

## Usage

### API

Add two optional fields to any writing request:

```json
{
  "text": "Your AI-sounding draft here...",
  "mode": "human_written",
  "rewrite_level": "max",
  "use_local_llm": true,
  "llm_model": "qwen2.5:14b"
}
```

Supported modes that benefit most: `human_written`, `academic`, `paraphrase`, `formal`.

### Behaviour

- When `use_local_llm=false` (default) → pure deterministic engine (fast, reproducible).
- When `use_local_llm=true` and Ollama is available → local model is used.
- If Ollama is down or the model is missing → automatic fallback to the deterministic engine + a warning in the response.

The response includes:

```json
{
  "engine": "Ollama Local LLM",
  "used_local_llm": true,
  ...
}
```

or

```json
{
  "engine": "HumaniseAI Deterministic Writer",
  "used_local_llm": false,
  "warnings": ["Local LLM was requested but unavailable; deterministic engine was used."]
}
```

## Status endpoint

`GET /api/v1/models/status` now reports:

```json
"local_llm": {
  "name": "Ollama Local LLM",
  "available": true,
  "host": "http://127.0.0.1:11434",
  "default_model": "qwen2.5:14b",
  "models": ["qwen2.5:14b", "..."]
}
```

## Design notes

- The LLM prompt is tightly constrained: preserve meaning, citations, numbers and technical terms; output only the rewritten text.
- Temperature is kept low (0.4) for controlled rewriting.
- Quality checks still run after the LLM pass.
- Caching is disabled for LLM results by default (model output can vary).

## Future improvements

- Sentence-level selective rewriting (only send high AI-score sentences).
- Semantic similarity guard to reject meaning drift.
- Support for llama.cpp / other local backends behind the same adapter interface.
