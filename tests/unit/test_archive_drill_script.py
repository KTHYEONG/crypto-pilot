"""Hermetic invariant guards for the weekly archive restore drill (fake docker, rclone and df on PATH)."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy" / "archive-mirror" / "drill.sh"
REMOTE = "testremote:archive"
PLAN_LINES = [
    {
        "sidecar": "index/bookDepth/2024-01/a.json.zst",
        "object_path": "objects/bookDepth/2024-01/a.parquet",
        "key": "k1",
        "etag": "e1",
        "object_bytes": 10,
        "restored_bytes": 20,
    },
    {
        "sidecar": "index/verbatim/bookDepth/2024-01/b.json.zst",
        "object_path": "objects/verbatim/bookDepth/2024-01/b.zip",
        "key": "k2",
        "etag": "e2",
        "object_bytes": 5,
        "restored_bytes": 5,
    },
]

FAKE_DOCKER = """#!{python}
import json, os, sys, time
args = sys.argv[1:]
record = os.environ["FAKE_RECORD"]
drill = os.path.join(os.environ["CRYPTO_PILOT_ROOT"], "data", "archive_mirror", "drill")
files = sorted(os.listdir(drill)) if os.path.isdir(drill) else []
with open(record, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({{"bin": "docker", "argv": args, "dir_files": files}}) + "\\n")
sub = args[args.index("mirror") + 1]
if sub == "drill-plan":
    with open(os.environ["FAKE_PLAN_FILE"], encoding="utf-8") as handle:
        sys.stdout.write(handle.read())
    sys.exit(int(os.environ.get("FAKE_PLAN_RC", "0")))
if sub == "restore":
    time.sleep(float(os.environ.get("FAKE_RESTORE_SLEEP", "0")))
    sys.exit(int(os.environ.get("FAKE_RESTORE_RC", "0")))
sys.exit(2)
"""

FAKE_RCLONE = """#!{python}
import json, os, sys
args = sys.argv[1:]
record = os.environ["FAKE_RECORD"]
drill = os.path.join(os.environ["CRYPTO_PILOT_ROOT"], "data", "archive_mirror", "drill")
files = sorted(os.listdir(drill)) if os.path.isdir(drill) else []
with open(record, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({{"bin": "rclone", "argv": args, "dir_files": files}}) + "\\n")
if args[0] == "copyto":
    with open(args[2], "w", encoding="utf-8") as handle:
        handle.write("x")
sys.exit(int(os.environ.get("FAKE_RCLONE_RC", "0")))
"""

FAKE_DF = """#!{python}
import os
print("Avail")
print(os.environ.get("FAKE_AVAIL", "1000000000000"))
"""


def _write_exe(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def harness(tmp_path: Path) -> dict[str, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_exe(bin_dir / "docker", FAKE_DOCKER.format(python=sys.executable))
    _write_exe(bin_dir / "rclone", FAKE_RCLONE.format(python=sys.executable))
    _write_exe(bin_dir / "df", FAKE_DF.format(python=sys.executable))
    plan = tmp_path / "plan.jsonl"
    plan.write_text("".join(json.dumps(line) + "\n" for line in PLAN_LINES), encoding="utf-8")
    root = tmp_path / "root"
    (root / "data" / "archive_mirror" / "_status").mkdir(parents=True)
    return {"tmp": tmp_path, "bin": bin_dir, "root": root, "plan": plan, "record": tmp_path / "record.jsonl"}


def _env(harness: dict[str, Path], **overrides: str) -> dict[str, str]:
    tmp = harness["tmp"]
    env = {
        "PATH": f"{harness['bin']}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp),
        "CRYPTO_PILOT_ROOT": str(harness["root"]),
        "LOG_DIR": str(tmp / "logs"),
        "RCLONE_BIN": str(harness["bin"] / "rclone"),
        "MIRROR_REMOTE": REMOTE,
        "DRILL_MAX_BYTES": "1000",
        "DRILL_FREE_FLOOR_BYTES": "100",
        "FAKE_PLAN_FILE": str(harness["plan"]),
        "FAKE_RECORD": str(harness["record"]),
    }
    env.update(overrides)
    return env


def _run(harness: dict[str, Path], **overrides: str) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    result = subprocess.run(  # noqa: S603 - fixed argv: repo drill script in hermetic test
        ["/bin/bash", str(SCRIPT)],
        env=_env(harness, **overrides),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    records = []
    if harness["record"].exists():
        records = [json.loads(line) for line in harness["record"].read_text(encoding="utf-8").splitlines()]
    return result, records


def _log(harness: dict[str, Path]) -> str:
    logs = harness["tmp"] / "logs"
    return "".join(path.read_text(encoding="utf-8") for path in logs.glob("*.log")) if logs.exists() else ""


def _drill_dir(harness: dict[str, Path]) -> Path:
    return harness["root"] / "data" / "archive_mirror" / "drill"


def _rclone(records: list[dict]) -> list[dict]:
    return [r for r in records if r["bin"] == "rclone"]


def _docker(records: list[dict], sub: str) -> list[dict]:
    return [r for r in records if r["bin"] == "docker" and r["argv"][r["argv"].index("mirror") + 1] == sub]


def test_drill_cleans_dir_on_success(harness: dict[str, Path]) -> None:
    result, _ = _run(harness)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not _drill_dir(harness).exists()
    assert "step=done picks=2 verified=2 failed=0" in _log(harness)


def test_drill_cleans_dir_on_failure(harness: dict[str, Path]) -> None:
    result, _ = _run(harness, FAKE_RESTORE_RC="1")
    assert result.returncode == 3
    assert not _drill_dir(harness).exists()


def test_drill_cleans_dir_on_sigterm(harness: dict[str, Path]) -> None:
    env = _env(harness, FAKE_RESTORE_SLEEP="30")
    proc = subprocess.Popen(  # noqa: S603 - fixed argv: repo drill script in hermetic test
        ["/bin/bash", str(SCRIPT)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and not harness["record"].exists():
        time.sleep(0.05)
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=60)
    assert not _drill_dir(harness).exists()


def test_drill_removes_stale_dir_first(harness: dict[str, Path]) -> None:
    base = harness["root"] / "data" / "archive_mirror"
    stale = base / "drill"
    stale.mkdir()
    (stale / "leftover.bin").write_text("old", encoding="utf-8")
    (base / "index").mkdir()
    (base / "index" / "keep.json.zst").write_text("i", encoding="utf-8")
    (base / "outbox").mkdir()
    result, records = _run(harness)
    assert result.returncode == 0, result.stdout + result.stderr
    first_docker = _docker(records, "drill-plan")[0]
    assert "leftover.bin" not in first_docker["dir_files"]
    assert (base / "index" / "keep.json.zst").exists()
    assert (base / "outbox").is_dir()


def test_drill_low_disk_exits_4_without_download(harness: dict[str, Path]) -> None:
    result, records = _run(harness, FAKE_AVAIL="1000")
    assert result.returncode == 4
    assert _rclone(records) == []
    assert not _drill_dir(harness).exists()


def test_drill_never_writes_drive(harness: dict[str, Path]) -> None:
    _, records = _run(harness)
    calls = _rclone(records)
    assert calls
    for call in calls:
        argv = call["argv"]
        assert argv[0] == "copyto"
        assert argv[1].startswith("testremote:")
        assert not argv[2].startswith("testremote:")
        assert not any(arg.startswith("--delete") for arg in argv)


def test_drill_one_pick_on_disk_at_a_time(harness: dict[str, Path]) -> None:
    _, records = _run(harness)
    for record in records:
        objects = [name for name in record["dir_files"] if name.startswith("object.")]
        assert len(objects) <= 1


def test_drill_uses_drive_sidecar(harness: dict[str, Path]) -> None:
    _, records = _run(harness)
    sidecar_copies = [r for r in _rclone(records) if r["argv"][2].endswith("sidecar.json.zst")]
    assert sidecar_copies
    assert {r["argv"][1] for r in sidecar_copies} == {f"{REMOTE}/{line['sidecar']}" for line in PLAN_LINES}
    restores = _docker(records, "restore")
    assert restores
    assert all("/app/data/archive_mirror/drill/sidecar.json.zst" in r["argv"] for r in restores)


def test_drill_lock_busy_exits_75(harness: dict[str, Path]) -> None:
    lock_path = harness["root"] / "data" / "archive_mirror" / "_status" / "drill.lock"
    with lock_path.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result, records = _run(harness)
    assert result.returncode == 75
    assert records == []


@pytest.mark.parametrize("override", [{"DRILL_PER_GROUP": "0"}, {"DRILL_MAX_BYTES": "ten"}])
def test_drill_invalid_setting_exits_1(harness: dict[str, Path], override: dict[str, str]) -> None:
    result, records = _run(harness, **override)
    assert result.returncode == 1
    assert records == []
    assert "status=invalid" in _log(harness)


def test_drill_script_is_executable() -> None:
    assert os.access(SCRIPT, os.X_OK)


def test_old_drill_logs_pruned(harness: dict[str, Path]) -> None:
    logs = harness["tmp"] / "logs"
    stamp = time.time() - 91 * 86400
    old_drill = logs / "crypto-pilot-archive-drill-2026-09-01.log"
    old_mirror = logs / "crypto-pilot-archive-mirror-2026-09-01.log"
    logs.mkdir(parents=True)
    for path in (old_drill, old_mirror):
        path.write_text("old\n", encoding="utf-8")
        os.utime(path, (stamp, stamp))
    result, _ = _run(harness)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not old_drill.exists()
    assert old_mirror.exists()
