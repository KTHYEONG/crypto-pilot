"""Operator command that syncs the never-pruned ML tilt history store from the live 1h and funding lake."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import pandas as pd

from src.market_data.ml_history import MlHistoryCapacityError, MlHistoryGapError, sync_ml_history

_EXIT_CAPACITY: int = 4
_EXIT_GAP: int = 5


def run_ml_history_sync_command(args: argparse.Namespace) -> None:
    """Sync the store and print the report as one JSON line.

    Raises:
        SystemExit: 4 when the store cap or free-space floor would be breached, 5 on a source gap;
            nothing is written in either case.
    """
    try:
        report = sync_ml_history(Path(args.source_root), Path(args.store_root), now=pd.Timestamp.now(tz="UTC"))
    except MlHistoryCapacityError as exc:
        print(f"ml-history-sync capacity: {exc}", file=sys.stderr)  # noqa: T201 -- operator command diagnostics
        raise SystemExit(_EXIT_CAPACITY) from exc
    except MlHistoryGapError as exc:
        print(f"ml-history-sync gap: {exc}", file=sys.stderr)  # noqa: T201 -- operator command diagnostics
        raise SystemExit(_EXIT_GAP) from exc
    print(json.dumps(dataclasses.asdict(report), sort_keys=True))  # noqa: T201 -- operator command prints the report
