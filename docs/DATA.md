# Data guide

HumaniseAI separates **writing data**, **detection data** and **derived artefacts**. Nothing in `data/`, `models/` or `storage/` is committed to Git.

## 1. Writing data: ASSET

[ASSET](https://github.com/facebookresearch/asset) (Alva-Manchego et al., 2020) is a multi-reference sentence simplification dataset. It contains 2,359 English sentences, each with ten human-written simplifications covering splitting, compression and paraphrasing.

### Why ASSET

The Human-Written and Simple modes need examples of what people actually do when they make text clearer and more natural. ASSET provides human rewrites rather than synthetic LLM output, which makes it appropriate for a no-third-party-LLM system.

### Build the lexicon

```bash
humaniseai build-lexicon --export-examples
# or, offline:
humaniseai build-lexicon --source-dir /path/to/asset/dataset --export-examples
```

The builder:

1. Downloads only the plain-text ASSET files from GitHub.
2. Tokenises originals and references.
3. Aligns them with `difflib.SequenceMatcher`.
4. Extracts one-to-one lexical substitutions.
5. Filters source function words and rare pairs (`--min-count`, default 2).
6. Writes `data/processed/asset_lexicon.json` with provenance metadata.

It also exports `data/processed/writing_examples.jsonl`, containing records with `source_text`, `target_text`, mode, tone, level, language, domain and licence. This is preparation for the optional local fine-tuning phase; no model is trained by default.

The writer does not use this lexicon by default. Many learned pairs are only right in the sentence they came from, so they can change the meaning elsewhere. Set `HUMANISEAI_LEARNED_LEXICON=1` to turn it on.

### Licence

ASSET is **CC BY-NC 4.0**. The derived lexicon is for non-commercial use with attribution. Cite:

```bibtex
@inproceedings{alva-manchego-etal-2020-asset,
  title = "{ASSET}: {A} Dataset for Tuning and Evaluation of Sentence Simplification Models with Multiple Rewriting Transformations",
  author = "Alva-Manchego, Fernando and Martin, Louis and Bordes, Antoine and Scarton, Carolina and Sagot, Beno{\^i}t and Specia, Lucia",
  booktitle = "Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics",
  year = "2020",
  pages = "4668--4679",
}
```

## 2. Detection data

The built-in detector is already trained; [DETECTION.md](DETECTION.md) lists its data and results. To train your own classifier instead, prepare a CSV:

```csv
text,label,domain,source_type
"Human-written passage...",human,academic,human
"Model-generated passage...",ai,academic,gpt-4
```

Recommended columns beyond `text` and `label` (metadata only):

- `sample_id`
- `source_type` (`human`, `ai`, `mixed`)
- `generation_model` where known
- `human_editing_status`
- `domain`
- `language`
- `source_provenance`
- `split`

Train and evaluate:

```bash
python training/scripts/train_detector.py data/detection/labelled.csv
python training/scripts/evaluate_detector.py data/detection/labelled.csv
```

The training script uses a stratified holdout split and records accuracy, precision, recall, F1 and ROC-AUC. Treat these as internal validation only; independent evaluation is required before making claims.

The architecture document suggests `slowjerm/MDAIGT` and HC3 as candidate sources. They are not downloaded automatically. If you use them, verify their licences, document provenance, and keep the detection dataset separate from the writing dataset.

## 3. Robustness data

No RAID data is redistributed. The robustness module implements the attack definitions from the RAID paper so you can generate adversarial variants of your own text and evaluate your own detector. Cite:

```bibtex
@inproceedings{dugan-etal-2024-raid,
  title = "RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors",
  author = "Dugan, Liam and Hwang, Alyssa and Trhlik, Filip and Ludan, Josh Magnus and Zhu, Andrew and Xu, Hainiu and Ippolito, Daphne and Callison-Burch, Chris",
  booktitle = "Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
  year = "2024",
  pages = "12463--12492",
}
```

## 4. Artefact layout

```text
data/
├── raw/asset/                 Downloaded ASSET plain-text files
├── processed/
│   ├── asset_lexicon.json     Weighted human-rewrite lexicon
│   └── writing_examples.jsonl Optional fine-tuning examples
└── detection/                 Your labelled detection CSVs (optional)

models/
├── detection_models/          Trained classifier + metadata
├── base_models/               Reserved for optional local models
├── writing_adapters/          Reserved for optional local adapters
└── checkpoints/               Reserved for training checkpoints

storage/
├── humaniseai.db              SQLite database
├── documents/                 Extracted text and exports
└── reports/                   Detection reports (JSON + HTML)
```

## 5. Reproducibility checklist

- Record the ASSET build date and `--min-count` value (stored in lexicon metadata).
- Keep detection data provenance and splits.
- Save writing configurations and seeds with outputs.
- Record model versions and holdout metrics in `model_versions`.
- Never mix human-written and AI-generated labels without documenting the source.