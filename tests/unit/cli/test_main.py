from __future__ import annotations

import argparse
import logging
import re

import pytest

from src.market_data.services import collection
from src.cli import main as cli_main
from src.cli.main import build_root_parser, main


def test_root_parser_exposes_the_two_groups() -> None:
    parser = build_root_parser()
    assert parser.parse_args(["data", "collect", "funding", "BTCUSDT", "--end", "2025-01-01"]).group == "data"
    assert build_root_parser(["lab", "horizon-diagnostic"]).parse_args(["lab", "horizon-diagnostic"]).group == "lab"


def test_root_parser_does_not_expose_provenance_group() -> None:
    # SCENARIO_MHS_REFACTOR_09: the provenance group was removed during the
    # legacy isolation refactor; only data + backtest + lab + live + ops remain.
    with pytest.raises(SystemExit):
        build_root_parser().parse_args(["provenance", "compare-runs"])


def test_root_parser_requires_a_group() -> None:
    with pytest.raises(SystemExit):
        build_root_parser().parse_args([])


def test_root_parser_requires_lab_command() -> None:
    with pytest.raises(SystemExit):
        build_root_parser(["lab"]).parse_args(["lab"])


def test_data_collect_funding_subcommand_parses_and_dispatches(monkeypatch) -> None:
    calls: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        collection, "collect_funding",
        lambda symbol, start, end: calls.append((symbol, start, end)),
    )
    main([
        "data", "collect", "funding", "BTCUSDT",
        "--start", "2022-04-01", "--end", "2025-01-01",
    ])
    assert calls == [("BTCUSDT", "2022-04-01", "2025-01-01")]


def test_data_collect_futures_ohlcv_parses_and_dispatches(monkeypatch) -> None:
    calls: list[tuple[str, str, str, str]] = []
    monkeypatch.setattr(
        collection, "collect_ohlcv",
        lambda symbol, timeframe, start, end: calls.append((symbol, timeframe, start, end)),
    )
    main(["data", "collect", "futures-ohlcv", "BTCUSDT", "1h", "--start", "2024-01-01"])
    assert calls[0][0:3] == ("BTCUSDT", "1h", "2024-01-01")
    assert calls[0][3], "end defaults to now and must be non-empty"


@pytest.mark.parametrize(
    "argv",
    [
        ["data", "collect", "metrics", "BTCUSDT", "--end", "2025-01-01"],
        ["data", "collect", "indicator-klines", "markPriceKlines", "BTCUSDT", "1h"],
        ["data", "collect", "bookdepth", "BTCUSDT"],
    ],
)
def test_data_collect_retired_collectors_are_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        build_root_parser().parse_args(argv)
    assert exc_info.value.code == 2


def test_lab_group_selection_skips_global_options() -> None:
    from src.cli.main import _lab_group_selected

    assert _lab_group_selected(["lab", "process-backtest"]) is True
    assert _lab_group_selected(["--log-level", "DEBUG", "lab"]) is True
    assert _lab_group_selected(["--debug-streams", "lab"]) is True
    assert _lab_group_selected(["live", "status"]) is False
    assert _lab_group_selected([]) is False
    assert _lab_group_selected(["--help"]) is False
    assert _lab_group_selected(["--log-level", "lab"]) is False


def test_root_parser_lazily_registers_lab_from_parse_arguments() -> None:
    parser = build_root_parser([])
    assert parser.parse_args(["live", "status"]).group == "live"
    args = parser.parse_args(["lab", "horizon-diagnostic", "--start", "2021-01-01"])
    assert args.lab_command == "horizon-diagnostic"
    assert args.start == "2021-01-01"
    assert parser.parse_args(["lab", "process-backtest"]).lab_command == "process-backtest"


_EXIT_LINE = re.compile(
    r"^\[SYS\] stage=process group=(?P<group>\w+) handler=(?P<handler>\w+) status=(?P<status>\w+) "
    r"elapsed_s=\d+\.\d cpu_s=\d+\.\d rss_peak_mb=(\d+\.\d|na)$"
)


def _stub_parser(monkeypatch: pytest.MonkeyPatch, group: str, handler) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--debug-streams", action="store_true")
    parser.set_defaults(group=group, handler=handler)
    monkeypatch.setattr(cli_main, "build_root_parser", lambda argv=None: parser)


def _exit_lines(caplog: pytest.LogCaptureFixture) -> list[re.Match[str]]:
    matches = [_EXIT_LINE.match(r.getMessage()) for r in caplog.records if r.name == "src.cli.main"]
    return [m for m in matches if m is not None]


def _ok_handler(args: argparse.Namespace) -> None:
    return None


@pytest.mark.parametrize("group", ["live", "data", "backtest"])
def test_job_groups_emit_one_process_exit_line(group: str, monkeypatch, caplog) -> None:
    _stub_parser(monkeypatch, group, _ok_handler)
    with caplog.at_level(logging.INFO, logger="src.cli.main"):
        main([])
    lines = _exit_lines(caplog)
    assert len(lines) == 1
    assert (lines[0]["group"], lines[0]["handler"], lines[0]["status"]) == (group, "_ok_handler", "ok")


@pytest.mark.parametrize("group", ["archive", "lab", "ops", "evaluate"])
def test_other_groups_emit_no_process_exit_line(group: str, monkeypatch, caplog) -> None:
    # archive jobs own their log format; interactive groups stay quiet.
    _stub_parser(monkeypatch, group, _ok_handler)
    with caplog.at_level(logging.INFO, logger="src.cli.main"):
        main([])
    assert [r for r in caplog.records if r.name == "src.cli.main"] == []


@pytest.mark.parametrize(
    ("code", "status"),
    [(0, "ok"), (None, "ok"), (3, "exit_3"), ("secret message", "exit_msg")],
)
def test_system_exit_code_is_preserved_and_summarized(code, status, monkeypatch, caplog) -> None:
    def _exits(args: argparse.Namespace) -> None:
        raise SystemExit(code)

    _stub_parser(monkeypatch, "live", _exits)
    with caplog.at_level(logging.INFO, logger="src.cli.main"), pytest.raises(SystemExit) as raised:
        main([])
    assert raised.value.code == code
    lines = _exit_lines(caplog)
    assert [m["status"] for m in lines] == [status]
    assert "secret" not in caplog.text


def test_handler_exception_propagates_with_error_status(monkeypatch, caplog) -> None:
    def _boom(args: argparse.Namespace) -> None:
        raise RuntimeError("boom")

    _stub_parser(monkeypatch, "data", _boom)
    with caplog.at_level(logging.INFO, logger="src.cli.main"), pytest.raises(RuntimeError, match="boom"):
        main([])
    assert [m["status"] for m in _exit_lines(caplog)] == ["error"]


def test_summary_failure_never_changes_the_exit_status(monkeypatch) -> None:
    # liveness-check's exit code is consumed by the host script; the summary line is best effort.
    def _exits(args: argparse.Namespace) -> None:
        raise SystemExit(7)

    def _broken() -> float:
        raise OSError("getrusage failed")

    _stub_parser(monkeypatch, "live", _exits)
    monkeypatch.setattr(cli_main, "cpu_seconds", _broken)
    with pytest.raises(SystemExit) as raised:
        main([])
    assert raised.value.code == 7
