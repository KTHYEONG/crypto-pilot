# ML tilt boundary retrain data flow

The flow-momentum ML tilt (C1) uses one LightGBM model per scheduled boundary. Boundary models are trained
daily on the VPS from a never-pruned history store, gated, and placed atomically. The live daemon only reads
the placed models and the status file.

## Components

- **History store** (`src/market_data/ml_history.py`, `data ml-history-sync`): column-pruned per-symbol
  parquet of 1h OHLCV (`timestamp, close, quote_vol, taker_buy_quote`) and funding (`timestamp, funding_rate`),
  laid out like the futures root so it can be mounted as one. The store only appends closed bars newer than
  its last row. Store rows are immutable; overlapping values that differ are counted, not replaced.
- **Fail-closed sync gates**: a symbol whose source history starts after its stored end is a gap (reseed
  required). A new symbol is accepted only as a fresh listing, not a history pruned before the store saw it.
  An empty store is seeded. Capacity is checked before any write against a byte cap and a free-space floor.
- **Boundary job** (`src/application/ml_tilt_boundary_job.py`, `backtest ml-boundary-job`): trains the earliest
  missing scheduled boundary, at most one per run, and reports one of `PLACED`, `UP_TO_DATE`, `AWAITING_DATA`,
  `DEFERRED_MEMORY`, `DEFERRED_DISK`, `REJECTED`, `FAILED` in a status file. `DEFERRED_DISK` is part of the
  status vocabulary, and the job does not emit it yet.
- **Training gates** (`src/strategy/ml_tilt_gates.py`): unrecorded early symbol ends must not change training
  rows, and a new boundary must be an exact one-step extension of the previous model (boundary step, feature
  names, values digest, LightGBM version, exact row growth).
- **Status file** (`src/strategy/ml_tilt_status.py`): JSON at `data/state/ml_tilt_train/status.json`, written
  durably. A malformed file reads as absent.

## Job order

1. Missing scheduled boundaries up to the next UTC day; none means `UP_TO_DATE`.
2. The 1h source must reach `label_data_end(target)`; otherwise `AWAITING_DATA`.
3. Available memory must reach the admission floor before any panel loads; otherwise `DEFERRED_MEMORY`.
4. Load the source, build features, run the training gates, and check the extension against the previous model.
5. Save into `models_dir/.staging/`, then `os.replace` into `models_dir`. The directory must reload cleanly
   afterwards, or the placed file is removed and the job rejects. The staging directory is always removed.
6. Write the status. Gate failures are `REJECTED`; other exceptions are `FAILED` and re-raised.

Rehearsal (`--rehearse <stored boundary>`) retrains a stored boundary into a temporary directory and gates it
against its stored predecessor. It prints one JSON line and never writes the status file or `models/*.json`.

## Schedule and isolation

- systemd timer `crypto-pilot-ml-train` runs `deploy/ml-train/run.sh` at two slots, 00:20 and 21:25 UTC. The run
  refuses to start inside 22:40-00:15 UTC and takes a lock, so runs never overlap. Each slot ends before the next
  quiet window. The 00:20 slot is primary: the live 1h lake is written only by the daemon cycle (about 23:00-23:32 UTC),
  so the first trainable moment for boundary day B is after the B-1 cycle. At 21:25 on B-1 the lake still ends one
  hour short of `label_data_end(B)`. The 21:25 slot is the retry; it starts after the krx host disk watch (21:10).
- The sync container (1 GiB) runs first. If it fails, training does not run. The training container (4 GiB)
  mounts the store read-only as the futures root and the strategy store read-only. Only the model directory and
  the status directory are writable. Neither container gets secrets.
  Training features are built from snapshot rows in column blocks and must stay bit-identical to
  `member_rank_features`; the admission floor is 3.5 GiB of available memory.
- Exit codes: 0 placed, up to date, or awaiting data; 75 deferred before the target boundary day; 1 deferred on or
  after it (the last chance before that boundary's cycle, so the failure alerts immediately); 3 rejected; 1 failed. A
  failed sync exits with its own code (4 capacity, 5 gap) and skips training. The timer tolerates 75 only.

## Disk bound

The store is capped at 3 GiB and must leave at least 20 GiB free on the host. Growth is about 55 MB per year.
Nothing in this flow deletes data or prunes the live lake.

## Manual fallback

Local training uses `backtest ml-train --until <boundary> --out <dir>`. Its semantics match the job's.
