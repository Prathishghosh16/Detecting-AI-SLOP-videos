#!/usr/bin/env bash
# Parallel download of a Kaggle kernel's output (one stream is throttled to ~0.5 MB/s): N streams over file patterns,
# priority order DINOv2 std -> DINOv2 qeq -> CLIP std -> CLIP qeq. Resumable (kaggle keeps .kaggle-partial markers).
#   fetch_output.sh <kernel> <dest> <job letter> [parallel]
set -uo pipefail
K="$1"; DEST="$2"; J="$3"; P="${4:-6}"
cd "$(dirname "$0")/../.."
export KAGGLE_API_TOKEN="$(security find-generic-password -s kaggle_api_token -w 2>/dev/null)"
mkdir -p "$DEST"
{
  echo 'run_embed|failures|timing|stdout|ids_'
  for enc in dinov2-small/std dinov2-small/qeq clip-vit-base-patch16/std clip-vit-base-patch16/qeq; do
    for g in 0 1; do for h in '[0-4]' '[5-9]'; do echo "${enc}/${J}${g}_000${h}"; done; done
  done
} | xargs -P "$P" -I{} sh -c '.venv/bin/kaggle kernels output "'"$K"'" -p "'"$DEST"'" --file-pattern "{}" --page-size 200 -q >/dev/null 2>&1; echo "done: {}"'
echo "ALL DONE $(date)"
