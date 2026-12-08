#!/usr/bin/env bash
# Print the commit of the newest production deployment whose latest status is success.
# Usage: last_deployed_sha.sh OWNER/REPO   (needs GH_TOKEN with deployments:read)
#   exit 0  sha printed
#   exit 1  no successful deployment found or the API failed (caller must treat the range as unknown)
# A runtime commit whose run failed before deploying must still count as undeployed on the next push,
# so the change range starts at what actually reached production, not at the previous push.
set -uo pipefail
repo="${1:-}"
[ -n "$repo" ] || exit 1
ids="$(gh api "repos/$repo/deployments?environment=production&per_page=30" -q '.[] | "\(.id) \(.sha)"' 2>/dev/null)" || exit 1
while read -r id sha; do
  [ -n "$id" ] || continue
  state="$(gh api "repos/$repo/deployments/$id/statuses?per_page=1" -q '.[0].state // ""' 2>/dev/null)" || exit 1
  if [ "$state" = "success" ]; then
    echo "$sha"; exit 0
  fi
done <<< "$ids"
exit 1
