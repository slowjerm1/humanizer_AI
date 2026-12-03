# Academic document review

HumaniseAI includes a local, deterministic academic document scanner and a protected-content comparison endpoint.

## Workflow

1. Open **Academic Document Scanner** in the sidebar.
2. Paste a complete assignment or upload a TXT, DOCX or PDF file.
3. Run **Scan entire document** to review section structure, sentence length, repeated sentences, formulaic expressions, evidence-oriented claims and possible interpretation gaps.
4. Inspect the protected-content inventory: detectable author–date / numeric citations, numbered citations, DOI/URLs, numbers and units, acronyms and quotations.
5. Paste a proposed revision and run **Compare preservation** before accepting it.

The scanner uses the existing local document extraction pipeline. PDF OCR remains optional and requires the local OCR extra and Tesseract.

## API

- `POST /api/v1/tools/academic-scan` with `{"text":"..."}`
- `POST /api/v1/tools/preservation-check` with `{"original":"...","revised":"..."}`

The scan returns document metrics, section summaries, review findings and a protected-content inventory. The comparison returns detectable protected-span differences and a character-level similarity ratio.

## Important limitations

- This is a transparent writing-quality and preservation aid, not an AI-authorship detector or detector-evasion feature.
- Citation matching is pattern-based. It cannot determine whether a source exists, whether it supports the sentence, or whether a citation style is correct.
- The claim/evidence and interpretation prompts are review cues, not automated misconduct findings.
- Text similarity and matching protected spans do not prove semantic equivalence. A researcher must verify argument, nuance, methodology, results and conclusions.
- The scanner does not rewrite a document automatically. Researcher approval remains necessary before changes are applied.
- Uploads and analysis use the local HumaniseAI server; no hosted LLM is called by these endpoints.
