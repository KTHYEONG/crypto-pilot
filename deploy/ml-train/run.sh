#!/usr/bin/env bash
# Daily ML tilt boundary retrain (timer 21:25 UTC): syncs the never-pruned history store, then trains at most one boundary
# in a memory-capped container. Training never runs inside the live daemon. Nothing here deletes files.
set -uo pipefail

CRYPTO_PILOT_ROOT="${CRYPTO_PILOT_ROOT:-$HOME/crypto-pilot}"
LOG_DIR="${LOG_DIR:-$HOME/logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/crypto-pilot-ml-train-$(date -u +%F).log}"
# No work inside this UTC window (start-end, may wrap midnight): the live daily cycle and the backup slots.
ML_TRAIN_QUIET_UTC="${ML_TRAIN_QUIET_UTC:-22:40-00:15}"
# Empty means the wall clock; an explicit HH:MM overrides it for a supervised run or a test.
ML_TRAIN_NOW_UTC="${ML_TRAIN_NOW_UTC:-}"
STATE_DIR="$CRYPTO_PILOT_ROOT/data/state/ml_tilt_train"

mkdir -p "$LOG_DIR" "$STATE_DIR" || exit 1
cd "$CRYPTO_PILOT_ROOT" || exit 1

log_line() { printf '%s\n' "$1" >> "$LOG_FILE"; }

# Minutes after midnight; fails on anything but HH:MM.
minutes_of() {
  [[ "$1" =~ ^([01][0-9]|2[0-3]):([0-5][0-9])$ ]] || return 1
  echo $((10#${BASH_REMATCH[1]} * 60 + 10#${BASH_REMATCH[2]}))
}

now_hhmm() { if [ -n "$ML_TRAIN_NOW_UTC" ]; then echo "$ML_TRAIN_NOW_UTC"; else date -u +%H:%M; fi; }

in_quiet_window() {
  local now start end
  now="$(minutes_of "$(now_hhmm)")" || return 2
  start="$(minutes_of "${ML_TRAIN_QUIET_UTC%-*}")" || return 2
  end="$(minutes_of "${ML_TRAIN_QUIET_UTC#*-}")" || return 2
  if [ "$start" -gt "$end" ]; then
    [ "$now" -ge "$start" ] || [ "$now" -lt "$end" ]
  else
    [ "$now" -ge "$start" ] && [ "$now" -lt "$end" ]
  fi
}

in_quiet_window
case $? in
  0)
    log_line "[SYS] stage=ml_train step=window status=quiet rc=0"
    exit 0
    ;;
  2)
    log_line "[SYS] stage=ml_train step=window status=invalid rc=1"
    exit 1
    ;;
esac

exec {RUN_FD}>"$STATE_DIR/run.lock" || exit 1
if ! flock -n "$RUN_FD"; then
  log_line "[SYS] stage=ml_train step=run_lock status=busy rc=75"
  exit 75
fi

log_line "[SYS] stage=ml_train step=window status=open"
rc=0
docker compose --profile ml-train run --rm --no-deps ml-history-sync >> "$LOG_FILE" 2>&1 || rc=$?
log_line "[SYS] stage=ml_train step=history_sync rc=$rc"
if [ "$rc" -ne 0 ]; then
  log_line "[SYS] stage=ml_train step=done rc=$rc"
  exit "$rc"
fi

rc=0
timeout --signal=TERM --kill-after=60 60m \
  docker compose --profile ml-train run --rm --no-deps ml-train >> "$LOG_FILE" 2>&1 || rc=$?
log_line "[SYS] stage=ml_train step=boundary_job rc=$rc"
log_line "[SYS] stage=ml_train step=done rc=$rc"
exit "$rc"
