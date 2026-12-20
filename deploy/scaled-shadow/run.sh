#!/usr/bin/env bash
# Daily scaled shadow sizing record (timer 16:30 UTC): one-shot run of the C2 follower image, no long-running service.
# Nothing here deletes files.
set -uo pipefail

CRYPTO_PILOT_ROOT="${CRYPTO_PILOT_ROOT:-$HOME/crypto-pilot}"
LOG_DIR="${LOG_DIR:-$HOME/logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/crypto-pilot-scaled-shadow-$(date -u +%F).log}"
# No work inside this UTC window (start-end, may wrap midnight): the live daily cycle and the backup slots.
SCALED_SHADOW_QUIET_UTC="${SCALED_SHADOW_QUIET_UTC:-22:40-00:15}"
# Empty means the wall clock; an explicit HH:MM overrides it for a supervised run or a test.
SCALED_SHADOW_NOW_UTC="${SCALED_SHADOW_NOW_UTC:-}"
STATE_DIR="$CRYPTO_PILOT_ROOT/data/state"

mkdir -p "$LOG_DIR" "$STATE_DIR" || exit 1
cd "$CRYPTO_PILOT_ROOT" || exit 1

log_line() { printf '%s\n' "$1" >> "$LOG_FILE"; }

# Minutes after midnight; fails on anything but HH:MM.
minutes_of() {
  [[ "$1" =~ ^([01][0-9]|2[0-3]):([0-5][0-9])$ ]] || return 1
  echo $((10#${BASH_REMATCH[1]} * 60 + 10#${BASH_REMATCH[2]}))
}

now_hhmm() { if [ -n "$SCALED_SHADOW_NOW_UTC" ]; then echo "$SCALED_SHADOW_NOW_UTC"; else date -u +%H:%M; fi; }

in_quiet_window() {
  local now start end
  now="$(minutes_of "$(now_hhmm)")" || return 2
  start="$(minutes_of "${SCALED_SHADOW_QUIET_UTC%-*}")" || return 2
  end="$(minutes_of "${SCALED_SHADOW_QUIET_UTC#*-}")" || return 2
  if [ "$start" -gt "$end" ]; then
    [ "$now" -ge "$start" ] || [ "$now" -lt "$end" ]
  else
    [ "$now" -ge "$start" ] && [ "$now" -lt "$end" ]
  fi
}

in_quiet_window
case $? in
  0)
    log_line "[SYS] stage=scaled_shadow step=window status=quiet rc=0"
    exit 0
    ;;
  2)
    log_line "[SYS] stage=scaled_shadow step=window status=invalid rc=1"
    exit 1
    ;;
esac

exec {RUN_FD}>"$STATE_DIR/scaled_shadow.lock" || exit 1
if ! flock -n "$RUN_FD"; then
  log_line "[SYS] stage=scaled_shadow step=run_lock status=busy rc=75"
  exit 75
fi

log_line "[SYS] stage=scaled_shadow step=window status=open"
rc=0
timeout --signal=TERM --kill-after=60 30m \
  docker compose run --rm --no-deps -T mhs-live-c2 uv run python -m src.cli.main live scaled-shadow </dev/null >> "$LOG_FILE" 2>&1 || rc=$?
log_line "[SYS] stage=scaled_shadow step=done rc=$rc"
exit "$rc"
