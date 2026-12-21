"""Funding series root selection for the strategy research path."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core import marks


def _stub_loader(monkeypatch, read: list[str]) -> None:
    def _load(path: str) -> pd.Series:
        read.append(path)
        return pd.Series([float(Path(path).stat().st_size)], dtype="float64")

    monkeypatch.setattr(marks, "load_funding_rates", _load)


def _canonical(monkeypatch, root: Path) -> None:
    monkeypatch.setattr(marks, "funding_path", lambda sym: root / f"{sym}.parquet")


def test_funding_dir_none_uses_canonical(monkeypatch, tmp_path) -> None:
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    (canonical / "A.parquet").write_bytes(b"canon")
    _canonical(monkeypatch, canonical)
    read: list[str] = []
    _stub_loader(monkeypatch, read)

    series, dropped = marks._load_funding_series(["A"])

    assert read == [str(canonical / "A.parquet")]
    assert series["A"].iloc[0] == 5.0
    assert dropped == {}


def test_funding_dir_overrides_canonical(monkeypatch, tmp_path) -> None:
    canonical = tmp_path / "canonical"
    override = tmp_path / "lake" / "funding"
    canonical.mkdir()
    override.mkdir(parents=True)
    (canonical / "A.parquet").write_bytes(b"canonical-bytes")
    (override / "A.parquet").write_bytes(b"ovr")
    _canonical(monkeypatch, canonical)
    read: list[str] = []
    _stub_loader(monkeypatch, read)

    series, _ = marks._load_funding_series(["A"], funding_dir=override)

    assert read == [str(override / "A.parquet")]
    assert series["A"].iloc[0] == 3.0


def test_funding_dir_missing_file_reported(monkeypatch, tmp_path) -> None:
    canonical = tmp_path / "canonical"
    override = tmp_path / "funding"
    canonical.mkdir()
    override.mkdir()
    (canonical / "B.parquet").write_bytes(b"canon")
    _canonical(monkeypatch, canonical)
    read: list[str] = []
    _stub_loader(monkeypatch, read)

    series, dropped = marks._load_funding_series(["B"], funding_dir=override)

    assert read == []
    assert "B" not in series
    assert dropped["B"] == "missing"
