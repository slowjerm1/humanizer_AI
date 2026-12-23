"""Fit how the two built-in models are combined, then measure the result.

Run after ``train_compact_detector.py`` with the same ``--data`` and ``--work``.
Weights are fitted on the calibration texts only. Accuracy is then measured on
separate test texts: newer AI models, other subjects and English learners.

    python training/scripts/evaluate_compact_detector.py --data DIR --work DIR
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
import train_compact_detector as training  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

from detection_engine.compact_transformer import MIN_WORDS, CompactDetector  # noqa: E402
from detection_engine.word_model import WordModel  # noqa: E402

VERSION = "5.0-built-in"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--resources", type=Path, default=training.RESOURCE.parent)
    args = parser.parse_args()
    transformer = CompactDetector(args.resources / training.RESOURCE.name)
    words = WordModel(args.resources / "word_model.npz")
    rng = random.Random(1)

    def features(texts: list[str]) -> np.ndarray:
        return np.array([[words.logit(text), transformer.document_logit(text)[0]] for text in texts])

    calibration = training.calibration_rows(args.data)
    x = features([row["text"] for row in calibration])
    y = np.array([row["label"] for row in calibration])
    blend = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(x, y)
    alone = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(x[:, :1], y)
    fitted = blend.predict_proba(x)[:, 1]
    weight = np.where(y == 1, 0.5 / (y == 1).mean(), 0.5 / (y == 0).mean())

    def probability(matrix: np.ndarray) -> np.ndarray:
        return blend.predict_proba(matrix)[:, 1]

    sets, table, confusion = training.test_sets(args.data, rng), [], dict.fromkeys(("tp", "fp", "tn", "fn"), 0)
    all_p, all_y, counted = [], [], set()
    for name, rows in sets.items():
        matrix = features([row["text"] for row in rows])
        labels = np.array([row["label"] for row in rows])
        p = probability(matrix)
        human, ai = labels == 0, labels == 1
        entry = {"set": name, "human": int(human.sum()), "ai": int(ai.sum())}
        if human.any():
            entry["human_flagged"] = round(float((p[human] >= 0.5).mean()), 3)
            entry["human_flagged_70"] = round(float((p[human] >= 0.7).mean()), 3)
        if ai.any():
            entry["ai_found"] = round(float((p[ai] >= 0.5).mean()), 3)
        if human.any() and ai.any():
            entry["auc"] = round(float(roc_auc_score(labels, p)), 3)
            entry["auc_words"] = round(float(roc_auc_score(labels, matrix[:, 0])), 3)
            entry["auc_transformer"] = round(float(roc_auc_score(labels, matrix[:, 1])), 3)
        table.append(entry)
        print(entry, flush=True)
        for row, value in zip(rows, p.tolist(), strict=True):
            key = training.normalise(row["text"])[:200]
            if key in counted:  # several sets reuse the same human texts
                continue
            counted.add(key)
            flagged = value >= 0.5
            confusion[("tp" if flagged else "fn") if row["label"] else ("fp" if flagged else "tn")] += 1
            all_p.append(value)
            all_y.append(row["label"])

    # How far the score moves when only an excerpt of a longer text is checked.
    ghost = training.find(args.data, "ghostbuster")
    held = json.loads((args.work / "held_out.json").read_text(encoding="utf-8"))
    names = sorted({row["group"] for row in held if row["domain"] in {"essay", "wp"}})
    moves: dict[int, list[float]] = {60: [], 120: [], 240: []}
    for name in rng.sample(names, min(70, len(names))):
        domain, file = name.split(":")
        for kind in ("human", "claude"):
            text = training.read(ghost / domain / kind / file)
            if len(text.split()) < 320:
                continue
            whole = blend.decision_function(features([text]))[0]
            for size, values in moves.items():
                piece = training.crop(text, size - 15, size + 15, rng)
                if piece:
                    values.append(abs(blend.decision_function(features([piece]))[0] - whole))
    limits = {size: float(np.quantile(values, 0.9)) for size, values in moves.items()}
    sizes = np.array(list(limits))
    slope, floor = np.polyfit(1 / np.sqrt(sizes), list(limits.values()), 1)
    if floor < 0:
        slope, floor = float(np.mean([limits[size] * size**0.5 for size in limits])), 0.0
    print("excerpt movement", limits, slope, floor)

    total = sum(confusion.values())
    share = np.abs(blend.coef_[0]) * x.std(0)
    payload = {
        "version": VERSION,
        "blend": {"words": blend.coef_[0][0], "transformer": blend.coef_[0][1], "intercept": blend.intercept_[0]},
        "word_only": {"words": alone.coef_[0][0], "intercept": alone.intercept_[0]},
        "transformer_share": round(float(share[1] / share.sum()), 2),
        "transformer_min_words": MIN_WORDS,
        "excerpt_spread": float(slope),
        "excerpt_floor": float(floor),
        "calibration": {
            "examples": len(y),
            "roc_auc": round(float(roc_auc_score(y, fitted)), 3),
            "brier_calibrated": round(float(brier_score_loss(y, fitted, sample_weight=weight)), 3),
            "dataset": "Fast-DetectGPT news, stories and medical answers",
        },
        "benchmark": {
            "accuracy": round((confusion["tp"] + confusion["tn"]) / total, 4),
            "accuracy_percent": round(100 * (confusion["tp"] + confusion["tn"]) / total, 1),
            "false_positive_rate": round(confusion["fp"] / (confusion["fp"] + confusion["tn"]), 4),
            "false_negative_rate": round(confusion["fn"] / (confusion["fn"] + confusion["tp"]), 4),
            "roc_auc": round(float(roc_auc_score(all_y, all_p)), 3),
            "confusion_matrix": confusion,
            "dataset": "EvoBench, DetectRL and English learners",
            "samples": total,
            "measured": True,
            "measured_on": date.today().isoformat(),
            "sets": table,
        },
    }
    path = args.resources / "built_in.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "benchmark"}, indent=1))
    print({key: value for key, value in payload["benchmark"].items() if key != "sets"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
