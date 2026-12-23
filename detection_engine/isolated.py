"""Run large PyTorch models without endangering the server.

With plenty of free memory a model is loaded once and kept. Otherwise it runs in
a short-lived helper process: everything, including PyTorch itself, is freed
when the check ends, so models can take turns on a small computer. If memory
does run out, the system stops the helper and the server keeps working.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from ai_engine.memory import available_memory_mb, has_free_memory

# Measured with PyTorch 2.16 and transformers 5 on CPU: importing them takes
# about 350 MB, and GPT-2 (a 500 MB file) then peaked at 655 MB in total. The
# weights are read straight from the file, so they are not all held in memory.
STACK_MB = 350
WORKING_MB = 150
WEIGHT_SHARE = 0.7

# Free memory above which models stay loaded inside the server.
KEEP_LOADED_MB = 2500
TIMEOUT_SECONDS = 240

_one_at_a_time = threading.Lock()


def requirement(weights_mb: int) -> int:
    """Free memory needed to load and run a PyTorch model of this file size."""
    return int(STACK_MB + WORKING_MB + WEIGHT_SHARE * weights_mb)


def shortage_note(required_mb: int) -> str:
    return (
        f"Skipped to protect the server: needs about {required_mb} MB of free memory and "
        f"{available_memory_mb()} MB is free right now. Close other programs and check again."
    )


def roomy() -> bool:
    return has_free_memory(KEEP_LOADED_MB)


def call(module: str, function: str, arguments: dict[str, Any], *, loaded: bool = False) -> Any:
    """Call ``module.function(**arguments)`` here or in a helper process.

    ``loaded`` says the model is already held by this process. Raises
    ``RuntimeError`` when the helper fails.
    """
    with _one_at_a_time:
        if loaded or roomy():
            return getattr(importlib.import_module(module), function)(**arguments)
        request = json.dumps({"module": module, "function": function, "arguments": arguments})
        try:
            done = subprocess.run(
                [sys.executable, "-m", "detection_engine.isolated"],
                input=request, capture_output=True, text=True, encoding="utf-8",
                cwd=Path(__file__).resolve().parents[1], timeout=TIMEOUT_SECONDS, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("The model took too long and was stopped.") from exc
    line = next((line for line in reversed(done.stdout.splitlines()) if line.startswith("RESULT ")), None)
    if line is None:
        if done.returncode < 0 or done.returncode in (137, 0xC0000017):
            raise RuntimeError("The model ran out of memory and was stopped. Close other programs and check again.")
        raise RuntimeError((done.stderr.strip().splitlines() or ["The model stopped unexpectedly."])[-1])
    answer = json.loads(line[len("RESULT "):])
    if "error" in answer:
        raise RuntimeError(answer["error"])
    return answer["value"]


def _main() -> None:
    # On Linux, ask the system to stop this helper first if memory runs out.
    with contextlib.suppress(OSError):
        Path("/proc/self/oom_score_adj").write_text("1000", encoding="ascii")
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    try:
        value = getattr(importlib.import_module(request["module"]), request["function"])(**request["arguments"])
        answer = {"value": value}
    except Exception as exc:  # noqa: BLE001 - passed back to the server
        answer = {"error": f"{type(exc).__name__}: {exc}"}
    print("RESULT " + json.dumps(answer), flush=True)


if __name__ == "__main__":
    _main()
