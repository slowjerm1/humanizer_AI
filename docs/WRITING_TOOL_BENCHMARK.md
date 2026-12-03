# Controlled writing-tool comparison

This benchmark provides a reproducible, local comparison framework for HumaniseAI and other writing tools. It is designed to support evidence-based product improvement, not to claim superiority or to optimise AI-detector outcomes.

## Run HumaniseAI baseline

From the repository root:

```bash
python scripts/compare_writing_tools.py
```

The script runs four deterministic HumaniseAI modes against the same fixed sample corpus. It writes timestamped JSON and CSV files to `evaluation/results/`. These result files are local and are not committed automatically.

## Add a manually generated QuillBot comparison

1. Open each source passage in QuillBot using the same paraphrasing mode and settings.
2. Copy the resulting text manually.
3. Create a local JSON file using the sample format below.
4. Run the benchmark with `--quillbot-results`.

```json
{
  "academic-methods-01": {
    "output": "Paste the complete QuillBot result here.",
    "elapsed_ms": null
  },
  "business-report-01": {
    "output": "Paste the complete QuillBot result here.",
    "elapsed_ms": null
  }
}
```

Do not include confidential or personally identifying text unless you have permission to process it. The tool does not connect to QuillBot, scrape its website or call a proprietary API.

## What is measured

- Word and sentence counts, average sentence length and Flesch reading ease.
- Trigram repetition and descriptive lexical overlap.
- Exact retention of selected citations, numeric expressions, acronyms, URLs and email addresses.
- Existing deterministic checks for citation, number, entity, terminology, structure, completeness, readability, repetition and basic grammar patterns.
- Local processing time and characters per second for HumaniseAI outputs.

Lexical overlap is not semantic similarity. A low overlap can reflect legitimate paraphrasing; a high overlap can still conceal a changed claim. Exact token retention does not establish that a citation supports the rewritten statement.

## Human evaluation rubric

For every output, complete the five fields in the JSON result or an accompanying review sheet:

| Dimension | Rating | Review question |
| --- | --- | --- |
| Meaning preservation | 1–5 | Are the original claims, relationships, qualifications and intent retained? |
| Grammar | 1–5 | Is the output grammatically correct and well punctuated? |
| Clarity | 1–5 | Can the intended reader understand it without unnecessary effort? |
| Contextual fit | 1–5 | Is the register appropriate for the academic, business, technical or policy context? |
| Factual accuracy | 1–5 | Are all facts, figures, names and citations accurate and not embellished? |

Use the same rubric and preferably two independent reviewers for all tools. Define rating anchors before scoring: 1 = unacceptable, 3 = adequate with material edits, 5 = publication-ready with no material issues. Record reviewer notes and resolve disagreements transparently.

## Fair comparison requirements

- Use exactly the same source text for each tool.
- Record each product's mode, model/version, settings and date.
- Record the device and hardware for local latency measurements.
- Repeat timed runs and report median and range; do not compare a single local run with an unrecorded cloud request.
- Do not rank tools when inputs, modes or settings differ.
- Keep the original source and every output so results can be audited.

## Limitations and integrity

No detector score is collected or optimised. This benchmark does not determine whether text was written by a human or AI. Automated metrics cannot establish semantic equivalence, factual correctness, academic integrity or overall writing quality. Human review is mandatory before making comparative claims. No results are pre-filled and no superiority claim is made.
