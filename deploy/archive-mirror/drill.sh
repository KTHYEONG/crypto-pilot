#!/usr/bin/env bash
# Weekly restore drill: fetches sampled mirror sources from Drive, rebuilds each in a bounded scratch dir, then deletes it.
# Read-only against Drive (copyto from the remote only, no lock); nothing persists on the host beyond the log.
set -uo pipefail

CRYPTO_PILOT_ROOT="${CRYPTO_PILOT_ROOT:-$HOME/crypto-pilot}"
LOG_DIR="${LOG_DIR:-$HOME/logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/crypto-pilot-archive-drill-$(date -u +%F).log}"
RCLONE_BIN="${RCLONE_BIN:-$(command -v rclone 2>/dev/null || echo "$HOME/.local/bin/rclone")}"
MIRROR_REMOTE="${MIRROR_REMOTE:-gdrive:quant-lake/live/crypto-pilot/archive_mirror}"
DRILL_MAX_BYTES="${DRILL_MAX_BYTES:-4294967296}"
DRILL_FREE_FLOOR_BYTES="${DRILL_FREE_FLOOR_BYTES:-21474836480}"
DRILL_PER_GROUP="${DRILL_PER_GROUP:-1}"
# Drill session logs older than this many days are pruned at drill start (mirror logs are never touched).
MIRROR_LOG_RETENTION_DAYS="${MIRROR_LOG_RETENTION_DAYS:-90}"

ARCHIVE_ROOT="$CRYPTO_PILOT_ROOT/data/archive_mirror"
DRILL_DIR="$ARCHIVE_ROOT/drill"
CONTAINER_DRILL=/app/data/archive_mirror/drill
LOCK_FILE="$ARCHIVE_ROOT/_status/drill.lock"

mkdir -p "$LOG_DIR" "$ARCHIVE_ROOT/_status" || exit 1
cd "$CRYPTO_PILOT_ROOT" || exit 1

log_line() { printf '%s\n' "$1" >> "$LOG_FILE"; }

prune_old_logs() {
  local rc=0
  find "$LOG_DIR" -maxdepth 1 -type f -name 'crypto-pilot-archive-drill-*.log' -mtime +"$MIRROR_LOG_RETENTION_DAYS" -delete || rc=$?
  [ "$rc" -eq 0 ] || log_line "[SYS] stage=archive_drill step=log_prune rc=$rc"
}

# Only the exact drill directory under the mirror root may be removed.
drill_dir_ok() { [ "${DRILL_DIR##*/}" = drill ] && [ "$(dirname "$DRILL_DIR")" = "$ARCHIVE_ROOT" ]; }

cleanup() {
  if drill_dir_ok; then rm -rf -- "$DRILL_DIR"; fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

mirror_cmd() {
  docker compose --profile archive run --rm --no-deps archive-mirror \
    /app/.venv/bin/python -m src.cli.main archive mirror "$@"
}

free_bytes() { df -B1 --output=avail "$ARCHIVE_ROOT" 2>/dev/null | tail -n 1 | tr -d ' '; }

for setting in DRILL_MAX_BYTES DRILL_FREE_FLOOR_BYTES DRILL_PER_GROUP MIRROR_LOG_RETENTION_DAYS; do
  value="${!setting}"
  if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
    log_line "[SYS] stage=archive_drill step=config status=invalid name=$setting value=$value"
    exit 1
  fi
done

exec {LOCK_FD}>"$LOCK_FILE" || exit 1
if ! flock -n "$LOCK_FD"; then
  log_line "[SYS] stage=archive_drill step=lock status=busy"
  exit 75
fi
prune_old_logs

if drill_dir_ok; then rm -rf -- "$DRILL_DIR"; fi
mkdir -p "$DRILL_DIR" || exit 1

avail="$(free_bytes)"
if ! [[ "$avail" =~ ^[0-9]+$ ]]; then
  log_line "[SYS] stage=archive_drill step=disk status=unknown avail=$avail"
  exit 1
fi
if [ "$avail" -lt $((DRILL_MAX_BYTES + DRILL_FREE_FLOOR_BYTES)) ]; then
  log_line "[SYS] stage=archive_drill step=disk status=low avail=$avail"
  exit 4
fi

plan_rc=0
mirror_cmd drill-plan --max-bytes "$DRILL_MAX_BYTES" --per-group "$DRILL_PER_GROUP" \
  > "$DRILL_DIR/plan.jsonl" 2>>"$LOG_FILE" || plan_rc=$?
if [ "$plan_rc" -ne 0 ] || [ ! -s "$DRILL_DIR/plan.jsonl" ]; then
  log_line "[SYS] stage=archive_drill step=plan status=failed rc=$plan_rc"
  exit 1
fi

parsed="$(python3 -c '
import json, sys
for line in open(sys.argv[1], encoding="utf-8"):
    pick = json.loads(line)
    parts = pick["sidecar"].split("/")
    dataset = parts[2] if parts[1] == "verbatim" else parts[1]
    print("\t".join([dataset, pick["sidecar"], pick["object_path"], pick["key"], pick["etag"],
                     str(pick["object_bytes"]), str(pick["restored_bytes"])]))
' "$DRILL_DIR/plan.jsonl")" || {
  log_line "[SYS] stage=archive_drill step=plan status=unparsable"
  exit 1
}
if [ -z "$parsed" ]; then
  log_line "[SYS] stage=archive_drill step=plan status=empty"
  exit 1
fi

picks=0
verified=0
failed=0
while IFS=$'\t' read -r dataset sidecar object_path key etag object_bytes restored_bytes; do
  picks=$((picks + 1))
  rc=0
  ext="${object_path##*.}"
  need=$((object_bytes + restored_bytes + DRILL_FREE_FLOOR_BYTES))
  avail="$(free_bytes)"
  if ! [[ "$avail" =~ ^[0-9]+$ ]] || [ "$avail" -lt "$need" ]; then
    rc=4
  else
    "$RCLONE_BIN" copyto "$MIRROR_REMOTE/$object_path" "$DRILL_DIR/object.$ext" >> "$LOG_FILE" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
      "$RCLONE_BIN" copyto "$MIRROR_REMOTE/$sidecar" "$DRILL_DIR/sidecar.json.zst" >> "$LOG_FILE" 2>&1 || rc=$?
    fi
    if [ "$rc" -eq 0 ]; then
      mirror_cmd restore --sidecar "$CONTAINER_DRILL/sidecar.json.zst" --object "$CONTAINER_DRILL/object.$ext" \
        --key "$key" --etag "$etag" --out "$CONTAINER_DRILL/restored.bin" </dev/null >> "$LOG_FILE" 2>&1 || rc=$?
    fi
  fi
  rm -f -- "$DRILL_DIR/object.$ext" "$DRILL_DIR/sidecar.json.zst" "$DRILL_DIR/restored.bin"
  if [ "$rc" -eq 0 ]; then verified=$((verified + 1)); else failed=$((failed + 1)); fi
  log_line "[SYS] stage=archive_drill step=pick dataset=$dataset key=$key rc=$rc"
done <<< "$parsed"

log_line "[SYS] stage=archive_drill step=done picks=$picks verified=$verified failed=$failed"
if [ "$failed" -ne 0 ]; then exit 3; fi
exit 0
