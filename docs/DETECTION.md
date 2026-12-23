# How the AI Detector works

The score comes from two models that ship with the app. They run offline on NumPy, with no download, and use about 150 MB of memory.

| Part of the panel | What it is |
|---|---|
| **Transformer signal** | MiniLM, a six-layer transformer, trained on human and AI texts. Reads the whole text in overlapping parts. Needs at least 40 words |
| **Score** | The transformer combined with a word-pattern model (which words and word pairs are used), adjusted so that the percentage matches the share of AI texts seen in the calibration set |
| **Score band** | How far the score usually moves when another part of the same length is checked, measured on held-out texts |
| **Independent detector** | `Hello-SimpleAI/chatgpt-detector-roberta`, a separate model. Optional; does not change the score |
| **Perplexity** | How predictable GPT-2 finds the text. Optional; does not change the score |

The style signals (sentence length, word length and so on) explain a text, but no longer set its score. On the same test texts they did no better than guessing for newer AI models. The colours and scores of **single sentences** still come from those style signals, because one sentence is too short for the models.

## Measured accuracy

Tested on 5,590 different texts that were not used for training or calibration:

- **82.2%** were classified correctly (AI or human, split at 50%).
- **1.0%** of human texts were wrongly called AI.
- **32%** of AI texts were missed.

| Test set | Human texts | AI texts | Human texts wrongly flagged | AI texts found |
|---|---|---|---|---|
| EvoBench Claude | 147 | 300 | 8% | 79% |
| EvoBench Gemini | 147 | 300 | 8% | 75% |
| EvoBench GPT4o | 146 | 300 | 8% | 92% |
| EvoBench GPT4 | 146 | 300 | 8% | 87% |
| EvoBench LLaMA3 | 144 | 300 | 8% | 78% |
| EvoBench Qwen | 0 | 300 | - | 36% |
| DetectRL ChatGPT | 266 | 300 | 1% | 92% |
| DetectRL Claude-instant | 300 | 300 | 1% | 26% |
| DetectRL Google-PaLM | 299 | 300 | 1% | 46% |
| DetectRL Llama-2-70b | 300 | 300 | 1% | 66% |
| Human only: UK student essays | 300 | 0 | 0% | - |
| Human only: TOEFL essays | 89 | 0 | 3% | - |
| Human only: English learners (ETS) | 300 | 0 | 0% | - |
| Human only: English learners (Lang-8) | 300 | 0 | 0% | - |
| Human only: English learners (PELIC) | 300 | 0 | 1% | - |

What this means in practice:

- A low score does not show that a person wrote the text. About one AI text in three is missed, and more for Qwen, PaLM and the first Claude Instant.
- Polished human news, stories and medical answers are flagged more often (about 8%) than student and learner essays (0 to 3%).
- The newest AI models tested are GPT-4o, Claude 3.5, Gemini 1.5, Llama 3.3 and Qwen 2.5, all from 2024. Later models have not been tested.
- The texts are English. AI text that a person has edited has not been tested separately.

The score is an estimate. Do not use it as proof in an academic, employment or legal decision.

## The optional larger models

```bash
pip install -e ".[dev,ml,hf]"
humaniseai detectors --download   # optional; otherwise the first check downloads them
```

They need about 1.5 GB of disk space, plus PyTorch itself. When the first check starts a download, the app says so; check again when it has finished. Set `HUMANISEAI_AUTO_DOWNLOAD=0` to stop the app from downloading models.

| Free memory | What happens |
|---|---|
| 2.5 GB or more | Models stay loaded, so later checks are quick |
| About 850 MB to 2.5 GB | Each model runs in a helper process and is then removed from memory. This adds several seconds to a check |
| About 740 to 850 MB | GPT-2 is replaced by the smaller DistilGPT-2; the independent detector is skipped |
| Less | Both are skipped, with the reason shown. The score is not affected |

If memory runs out, only the helper process stops, not the app.

## Using your own models

- **Retrain detector**, or a `model.joblib` in `models/detection_models/`, replaces the word-pattern model. A model trained on a few dozen examples will normally be weaker than the built-in one. Delete `model.joblib` to go back.
- A fine-tuned checkpoint in `models/detection_models/transformer/`, or `HUMANISEAI_TRANSFORMER_MODEL`, replaces the transformer. If it cannot run, the built-in one is used and the panel says why.

## Training data and reproducing the result

| Data | Used for | Licence |
|---|---|---|
| MiniLM (`all-MiniLM-L6-v2`) | Starting weights | Apache-2.0 |
| [Ghostbuster](https://github.com/vivek3141/ghostbuster-data) (Verma et al.) | Training: essays, news, stories | CC BY 3.0 |
| [CHEAT](https://github.com/botianzhe/CHEAT) (Yu et al.) | Training: research abstracts | MIT |
| [ChatGPT detection corpus](https://github.com/rexshijaku/chatgpt-generated-text-detection-corpus) | Training: short essays | MIT |
| [Fast-DetectGPT](https://github.com/baoguangsheng/fast-detect-gpt) (Bao et al.) | Calibration | MIT |
| [EvoBench](https://github.com/xxiaoyuuuu/EvoBench), [DetectRL](https://github.com/NLP2CT/DetectRL), learner essays from Ghostbuster | Testing only | see each project |

The datasets are not included here. Test texts that also occur in the training sources are removed, and a text used by several test sets counts once in the totals.

```bash
python training/scripts/train_compact_detector.py --data DATASETS --encoder MINILM --work WORK
python training/scripts/evaluate_compact_detector.py --data DATASETS --work WORK
```

Training takes about 50 minutes on two CPU cores.

## Rewriting against the detector

`ai_engine/refiner.py` goes through a text sentence by sentence. It lists the hand-checked wordings that fit, scores each with the built-in models, and keeps those that lower the score. An edit is dropped when it adds a grammar error or repeats a word. Citations, numbers and quotations are not touched. One request spends up to 60 seconds; a 1,050-word text was finished in our test and a 2,450-word one was not. The app says when part of a text was left.

Measured on 112 AI-written texts of 90 to 300 words, all scoring 60% or more, that were not used to write the rules. "Before this change" is the last draft of the older rewriter.

| Texts (16 each) | Original | Before this change | Now |
| --- | --- | --- | --- |
| Abstracts, GPT-3.5 | 89.9 | 84.8 | 47.7 |
| College essays | 91.4 | 89.4 | 67.9 |
| Llama 3 | 85.2 | 84.7 | 67.9 |
| Gemini 1.5 | 87.0 | 85.4 | 74.0 |
| GPT-4 | 87.2 | 86.8 | 74.6 |
| Claude 3 and 3.5 | 89.9 | 89.8 | 82.4 |
| GPT-4o | 90.8 | 90.3 | 86.4 |
| **All** | **88.8** | **87.3** | **71.6** |

Of the 112, 43 ended below 70% (5 before) and 14 below 45% (none before).

The rewriter and the score use the same models, so these figures show how far the rules can move this detector. They say nothing about any other detector, and a low score does not show that a person wrote the text.
