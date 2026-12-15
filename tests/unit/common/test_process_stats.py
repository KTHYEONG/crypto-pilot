from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.common import process_stats


def test_parse_vm_hwm_reads_kib_as_mib() -> None:
    text = "Name:\tpython\nVmPeak:\t  900000 kB\nVmHWM:\t  204800 kB\nVmRSS:\t  100000 kB\n"
    assert process_stats.parse_vm_hwm_mb(text) == pytest.approx(200.0)


@pytest.mark.parametrize("text", ["", "VmRSS:\t100 kB\n", "VmHWM:\n", "VmHWM:\tabc kB\n"])
def test_parse_vm_hwm_returns_none_when_absent_or_malformed(text: str) -> None:
    assert process_stats.parse_vm_hwm_mb(text) is None


def test_peak_rss_ignores_getrusage_so_inherited_parent_peaks_cannot_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    # A forked child inherits the parent's ru_maxrss; the reading must come from the kernel's per-image VmHWM.
    def _inherited(*_args: object) -> object:
        raise AssertionError("ru_maxrss must not be consulted")

    monkeypatch.setattr(process_stats.resource, "getrusage", _inherited)
    assert process_stats.peak_rss_mb() is not None or not Path("/proc/self/status").exists()


def test_peak_rss_is_none_when_status_is_unreadable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(process_stats, "PROC_SELF_STATUS", tmp_path / "missing")
    assert process_stats.peak_rss_mb() is None


@pytest.mark.skipif(not process_stats.PROC_SELF_STATUS.exists(), reason="needs Linux /proc")
def test_peak_rss_mb_matches_kernel_high_water_mark() -> None:
    reading = process_stats.peak_rss_mb()
    assert reading is not None
    assert 5.0 < reading < 1_000_000.0


def test_format_mb_uses_na_for_missing_reading() -> None:
    assert process_stats.format_mb(None) == "na"
    assert process_stats.format_mb(12.345) == "12.3"


def test_cpu_seconds_counts_busy_work() -> None:
    before = process_stats.cpu_seconds()
    deadline = time.process_time() + 0.05
    while time.process_time() < deadline:
        pass
    assert process_stats.cpu_seconds() - before >= 0.04
