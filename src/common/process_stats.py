"""Process-level resource readings for journal-only observability lines (never used for decisions)."""

from __future__ import annotations

import resource
from pathlib import Path
from typing import Final

PROC_SELF_STATUS: Final[Path] = Path("/proc/self/status")
UNAVAILABLE: Final[str] = "na"
_VM_HWM_FIELD: Final[str] = "VmHWM:"
_KIB_PER_MIB: Final[int] = 1024


def parse_vm_hwm_mb(status_text: str) -> float | None:
    """Peak resident set size in MiB from the text of ``/proc/<pid>/status``, ``None`` when absent or malformed."""
    for line in status_text.splitlines():
        if line.startswith(_VM_HWM_FIELD):
            fields = line.split()
            if len(fields) >= 2 and fields[1].isdigit():
                return int(fields[1]) / _KIB_PER_MIB
            return None
    return None


def peak_rss_mb() -> float | None:
    """Peak resident set size of this process in MiB (kernel ``VmHWM``), ``None`` when unreadable.

    ``getrusage().ru_maxrss`` is deliberately not used: a child created by fork/exec inherits the parent's
    high-water mark, so a process spawned by a larger parent would report the parent's peak. ``VmHWM`` is
    reset by ``exec`` and describes only this process image.
    """
    try:
        return parse_vm_hwm_mb(PROC_SELF_STATUS.read_text(encoding="utf-8"))
    except OSError:
        return None


def format_mb(value: float | None) -> str:
    """One-decimal MiB for a log field, ``na`` when the reading is unavailable."""
    return UNAVAILABLE if value is None else f"{value:.1f}"


def cpu_seconds() -> float:
    """User plus system CPU seconds consumed by this process (all threads); rusage counters are not inherited."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime
