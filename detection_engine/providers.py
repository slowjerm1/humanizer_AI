"""Independent external detector cross-checks.

On top of the built-in heuristic, this module adds *independent second opinions*
from sources that actually measure their own way:

* **local** - an open-source Hugging Face transformer detector that runs offline
  on this machine. No API key is needed and no text leaves the machine. It is
  optional: it activates automatically once ``transformers`` and ``torch`` are
  installed (``pip install 'humaniseai[hf]'``).
* **api** - third-party detector APIs that activate only when the matching API
  key environment variable is set. GPTZero and Sapling endpoints below are the
  documented public contracts.

Nothing here changes the built-in score. Results are attached to the report as
``external_checks`` so the UI can show real, independent numbers - and be honest
about which sources are configured.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

from ai_engine.memory import available_memory_mb, has_free_memory

logger = logging.getLogger(__name__)

USER_AGENT = "HumaniseAI/0.1 (+https://local.humaniseai)"

# The optional local HF detector is a ~0.5B-parameter model; loading it (plus
# torch) needs a lot of RAM, and the native allocator can abort the whole
# process when there is not enough. Below this much free RAM it is skipped with
# an explanatory result instead of risking the server.
REQUIRED_MEMORY_MB = 3500

# Default open-source detector. Small (~0.5B params) and CPU-friendly.
DEFAULT_HF_MODEL = os.environ.get(
    "HUMANISEAI_HF_DETECTOR_MODEL", "Hello-SimpleAI/chatgpt-detector-roberta"
)

_HF_PIPELINE = None  # cached transformers pipeline


def _key_set(env_name: str) -> bool:
    return bool(os.environ.get(env_name, "").strip())


def hf_installed() -> bool:
    """True when the optional local transformer stack is importable."""
    import importlib.util

    return all(
        importlib.util.find_spec(name) is not None for name in ("transformers", "torch")
    )


def detector_catalogue() -> list[dict]:
    """Describe every external detector and whether it is ready to run."""
    return [
        {
            "id": "local_hf",
            "label": "Local open-source model (Hugging Face)",
            "kind": "local",
            "configured": hf_installed(),
            "key_env": None,
            "model": DEFAULT_HF_MODEL,
            "private": True,
            "note": (
                "Runs offline on this machine. Enable with: pip install 'humaniseai[hf]'; "
                "override the model with HUMANISEAI_HF_DETECTOR_MODEL."
            ),
        },
        {
            "id": "gptzero",
            "label": "GPTZero",
            "kind": "api",
            "configured": _key_set("GPTZERO_API_KEY"),
            "key_env": "GPTZERO_API_KEY",
            "private": False,
            "note": "Third-party API; the text is sent to GPTZero. Set GPTZERO_API_KEY to enable.",
        },
        {
            "id": "sapling",
            "label": "Sapling.ai",
            "kind": "api",
            "configured": _key_set("SAPLING_API_KEY"),
            "key_env": "SAPLING_API_KEY",
            "private": False,
            "note": "Third-party API; the text is sent to Sapling. Set SAPLING_API_KEY to enable.",
        },
    ]


def _post_json(url: str, body: dict, headers: dict, timeout: float) -> dict:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT, **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _result(provider: dict, ok: bool, score=None, label=None, detail="", error=None) -> dict:
    return {
        "id": provider["id"],
        "label": provider["label"],
        "kind": provider["kind"],
        "ok": ok,
        "ai_score": None if score is None else round(float(score), 1),
        "verdict": label,
        "detail": detail,
        "error": error,
    }


def run_local_hf(text: str, model: str | None = None) -> dict:
    provider = next(entry for entry in detector_catalogue() if entry["id"] == "local_hf")
    if not hf_installed():
        return _result(
            provider, False, error="transformers/torch not installed (pip install 'humaniseai[hf]')"
        )
    global _HF_PIPELINE
    try:
        # Only guard the first load; once the model is resident the memory is spent.
        if _HF_PIPELINE is None and not has_free_memory(REQUIRED_MEMORY_MB):
            return _result(
                provider,
                False,
                error=(
                    f"Skipped to protect the server: needs ~{REQUIRED_MEMORY_MB} MB free "
                    f"RAM and only {available_memory_mb()} MB is available right now."
                ),
            )
        if _HF_PIPELINE is None:
            from transformers import pipeline

            _HF_PIPELINE = pipeline(
                "text-classification", model=model or DEFAULT_HF_MODEL, top_k=None
            )
        scores = _HF_PIPELINE(text[:4000], truncation=True)
        # top_k=None returns a list of {label, score} dicts.
        labels = {str(item["label"]).lower(): float(item["score"]) for item in scores}
        ai_prob = _ai_label_probability(labels)
        verdict = _verdict(ai_prob * 100)
        return _result(
            provider,
            True,
            score=ai_prob * 100,
            label=verdict,
            detail=f"Model: {model or DEFAULT_HF_MODEL}",
        )
    except Exception as exc:  # noqa: BLE001 - a detector failure must never break /detect
        logger.warning("local_hf detector failed: %s", exc)
        return _result(provider, False, error=str(exc))


def _ai_label_probability(labels: dict[str, float]) -> float:
    """Pick the AI-class probability out of arbitrary model label names."""
    for name, prob in labels.items():
        if any(token in name for token in ("chatgpt", "gpt", "ai", "fake", "machine", "generated")):
            return prob
    # Fall back: assume the last LABEL_n is AI, else the maximum.
    if "label_1" in labels:
        return labels["label_1"]
    return max(labels.values()) if labels else 0.0


def _verdict(score: float) -> str:
    if score >= 70:
        return "likely AI-generated"
    if score >= 45:
        return "possibly AI-assisted"
    return "likely human"


def run_gptzero(text: str, key: str, timeout: float = 30.0) -> dict:
    provider = next(entry for entry in detector_catalogue() if entry["id"] == "gptzero")
    try:
        payload = _post_json(
            "https://api.gptzero.me/v2/predict/text",
            {"document": text},
            {"x-api-key": key},
            timeout,
        )
        document = (payload.get("documents") or [{}])[0]
        probabilities = document.get("class_probabilities") or {}
        ai_prob = float(probabilities.get("ai", 0.0)) + float(probabilities.get("mixed", 0.0))
        return _result(
            provider,
            True,
            score=ai_prob * 100,
            label=document.get("predicted_class") or _verdict(ai_prob * 100),
            detail=document.get("result_message", ""),
        )
    except (urllib.error.URLError, ValueError, KeyError) as exc:
        return _result(provider, False, error=str(exc))


def run_sapling(text: str, key: str, timeout: float = 30.0) -> dict:
    provider = next(entry for entry in detector_catalogue() if entry["id"] == "sapling")
    try:
        payload = _post_json(
            "https://api.sapling.ai/api/v1/aidetect",
            {"key": key, "text": text},
            {"Authorization": f"Bearer {key}"},
            timeout,
        )
        # `score` is closer to 1 the more confident the text is AI-generated.
        ai_fraction = payload.get("ai_fraction")
        score = float(ai_fraction) if ai_fraction is not None else float(payload.get("score", 0.0))
        return _result(provider, True, score=score * 100, label=_verdict(score * 100))
    except (urllib.error.URLError, ValueError, KeyError) as exc:
        return _result(provider, False, error=str(exc))


def run_external_checks(
    text: str, providers: list[str] | None = None, timeout: float = 30.0
) -> list[dict]:
    """Run every configured external detector and return their real results.

    Unconfigured providers are skipped so this is cheap when no keys are set.
    """
    catalogue = {entry["id"]: entry for entry in detector_catalogue()}
    wanted = providers or list(catalogue)
    results: list[dict] = []
    for provider_id in wanted:
        entry = catalogue.get(provider_id)
        if entry is None:
            continue
        if provider_id == "local_hf":
            if hf_installed():
                results.append(run_local_hf(text))
        elif provider_id == "gptzero":
            key = os.environ.get("GPTZERO_API_KEY", "").strip()
            if key:
                results.append(run_gptzero(text, key, timeout))
        elif provider_id == "sapling":
            key = os.environ.get("SAPLING_API_KEY", "").strip()
            if key:
                results.append(run_sapling(text, key, timeout))
    return results
