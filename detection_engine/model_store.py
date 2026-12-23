"""Fetch optional Hugging Face models without holding up a request.

The first use of a model used to download several hundred megabytes inside the
detection request. Now the download runs in the background: the check returns at
once, says what is happening, and uses the model as soon as it is complete.
Files go to the normal Hugging Face cache and are fetched once.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

WEIGHTS = ("model.safetensors", "pytorch_model.bin")
RETRY_AFTER_SECONDS = 300

_OFFLINE = ("couldn't connect", "connection error", "connecterror", "offline mode", "max retries",
            "failed to resolve", "name resolution", "timed out", "requested files", "ssl", "localentrynotfound",
            "unreachable", "not known")

_lock = threading.Lock()
_threads: dict[str, threading.Thread] = {}
_errors: dict[str, tuple[float, str]] = {}


def explain_error(exc: Exception, model: str) -> str:
    """Turn a download or loading failure into something the user can act on."""
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    if "no space left" in lowered or "not enough free disk" in lowered:
        return f"There is not enough disk space to download {model}."
    if "upgrade torch" in lowered or "cve-2025-32434" in lowered:
        return f"{model} needs a newer PyTorch. Run: pip install --upgrade torch"
    if any(marker in lowered for marker in _OFFLINE):
        return (f"{model} could not be downloaded because huggingface.co cannot be reached. "
                "It will be tried again when you are online.")
    return text[:300]


def downloaded(model: str) -> bool:
    """True when a complete copy is on disk (or ``model`` is a local folder)."""
    if Path(model).is_dir():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    if not isinstance(try_to_load_from_cache(model, "config.json"), str):
        return False
    return any(isinstance(try_to_load_from_cache(model, name), str) for name in WEIGHTS)


def download(model: str) -> None:
    """Download only the files PyTorch needs. Weights go last, so that finding
    them in the cache means everything else is there too."""
    from huggingface_hub import hf_hub_download, list_repo_files

    files = [name for name in list_repo_files(model) if "/" not in name]
    weights = next((name for name in WEIGHTS if name in files), None)
    if weights is None:
        raise RuntimeError(f"{model} has no single-file PyTorch weights")
    for name in files:
        if name.endswith((".json", ".txt", ".model")) and not name.endswith(".index.json"):
            hf_hub_download(model, name)
    hf_hub_download(model, weights)


def _run(model: str) -> None:
    try:
        download(model)
        _errors.pop(model, None)
    except Exception as exc:  # noqa: BLE001 - reported to the user on the next check
        _errors[model] = (time.monotonic(), explain_error(exc, model))


def pending_note(model: str, size_mb: int | None = None) -> str | None:
    """``None`` when ready to load; otherwise why not, starting a download if needed.

    Set ``HUMANISEAI_AUTO_DOWNLOAD=0`` to stop the app from downloading models.
    """
    if downloaded(model):
        return None
    if os.environ.get("HUMANISEAI_AUTO_DOWNLOAD", "1").strip().lower() in {"0", "false", "no"}:
        return f"{model} is not downloaded. Run: humaniseai detectors --download"
    with _lock:
        failed = _errors.get(model)
        if failed and time.monotonic() - failed[0] < RETRY_AFTER_SECONDS:
            return failed[1]
        if model not in _threads or not _threads[model].is_alive():
            _errors.pop(model, None)
            _threads[model] = threading.Thread(target=_run, args=(model,), name=f"download {model}", daemon=True)
            _threads[model].start()
    size = f" (about {size_mb} MB, once only)" if size_mb else ""
    return f"Downloading {model}{size}. Run the check again when it has finished."
