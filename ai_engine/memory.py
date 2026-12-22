"""Best-effort free-memory probe for the heavy optional model stacks.

Loading PyTorch plus a reference language model needs roughly a gigabyte of RAM.
When the host is already tight on memory the *native* allocator aborts the whole
process (an out-of-memory inside Rust/OpenBLAS is not a Python exception, so no
``try`` can catch it). That would take the API down, which breaks the project's
contract that the optional extras must never be able to break the pipeline.

This probe lets those signals skip cleanly instead. It is advisory: when the
figure cannot be read it returns ``None`` and callers proceed as before, so the
behaviour is unchanged on hosts where the probe does not apply.
"""

from __future__ import annotations

import sys

_MB = 1024 * 1024


def available_memory_mb() -> int | None:
    """Free physical memory in MB, or ``None`` when it cannot be determined."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.ullAvailPhys // _MB)
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:  # noqa: BLE001 - a probe failure must never raise
        return None
    return None


def has_free_memory(min_mb: int) -> bool:
    """True when at least ``min_mb`` is free, or when memory is unmeasurable."""
    free = available_memory_mb()
    return True if free is None else free >= min_mb
