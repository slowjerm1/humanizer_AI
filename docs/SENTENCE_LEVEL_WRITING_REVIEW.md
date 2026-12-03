# Sentence-level writing-pattern review

The Academic Document Scanner includes an interactive **Sentence-level writing review** panel.

## Workflow

1. Paste or upload the assignment in the Research document field.
2. Select **Scan and highlight passages**.
3. Review highlighted sentences and the explanation labels, such as common academic formula, transition-heavy phrasing, broad wording or long sentence structure.
4. Select **Rewrite this passage** to request a local Ollama editorial suggestion.
5. Compare the original and suggested wording.
6. Select **Apply to document** only when the revision accurately reflects the researcher's intended meaning and evidence. The application updates that passage only and refreshes the scan.

The UI does not replace the whole document automatically. A stale suggestion is rejected if the source document changes while the rewrite is being generated.

## API

- `POST /api/v1/tools/scan-writing-patterns` accepts `{"text":"..."}` and returns sentence text, character offsets, review reasons, severity and suggested editorial action.
- `POST /api/v1/tools/refine` with `{"text":"...","task":"natural"}` supplies the local rewrite suggestion through the existing refinement service.

## Scope and limitations

This feature identifies generic, repetitive, formulaic or dense wording for editorial review. It does not label a sentence as AI-generated, estimate an AI-authorship probability, or optimise text against an external detector. A common academic expression may be appropriate in context and should not be changed merely because it is flagged.

The local refinement service protects recognised citations, quotations, numbers, URLs and technical spans where supported. The researcher must still verify that the revision preserves argument, qualifications, evidence and attribution. Review offsets refer to the exact source text scanned; the interface refuses to apply a suggestion if the source changed in the meantime.
