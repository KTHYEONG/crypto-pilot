import os
import shutil
import subprocess
from pathlib import Path

import pytest

BASH = shutil.which("bash") or "/bin/bash"
SCRIPT = Path(".github/scripts/last_deployed_sha.sh")

FAKE_GH = """#!/usr/bin/env bash
case "$2" in
  *"/deployments?"*) [ -n "$FAKE_DEPLOYS" ] || exit 1; printf '%b' "$FAKE_DEPLOYS" ;;
  *"/deployments/1/statuses"*) echo "${FAKE_STATE_1}" ;;
  *"/deployments/2/statuses"*) echo "${FAKE_STATE_2}" ;;
  *) exit 1 ;;
esac
"""


def _run(tmp_path: Path, deploys: str, state_1: str, state_2: str) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    gh = bin_dir / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_DEPLOYS": deploys,
        "FAKE_STATE_1": state_1,
        "FAKE_STATE_2": state_2,
    }
    return subprocess.run(  # noqa: S603 - fixed argv: bash + the repo script under test
        [BASH, str(SCRIPT), "o/r"], capture_output=True, text=True, env=env, check=False
    )


def test_skips_unsuccessful_newest_deployment(tmp_path: Path) -> None:
    result = _run(tmp_path, "1 newsha\\n2 oldsha\\n", "failure", "success")
    assert result.returncode == 0
    assert result.stdout.strip() == "oldsha"


def test_returns_newest_when_successful(tmp_path: Path) -> None:
    result = _run(tmp_path, "1 newsha\\n2 oldsha\\n", "success", "success")
    assert result.stdout.strip() == "newsha"


@pytest.mark.parametrize("deploys", ["", "1 newsha\\n"])
def test_unknown_base_exits_nonzero(tmp_path: Path, deploys: str) -> None:
    result = _run(tmp_path, deploys, "in_progress", "success")
    assert result.returncode == 1
    assert result.stdout.strip() == ""


def test_missing_repo_argument_exits_nonzero() -> None:
    result = subprocess.run(  # noqa: S603 - fixed argv: bash + the repo script under test
        [BASH, str(SCRIPT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
