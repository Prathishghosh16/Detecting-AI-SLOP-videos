#!/usr/bin/env bash
# Pack the code + configs + manifest Kaggle jobs need into <out>/code.tar.gz (no data, no secrets, no caches).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:?usage: build_bundle.sh OUT_DIR}"
mkdir -p "$OUT"
COPYFILE_DISABLE=1 tar -czf "$OUT/code.tar.gz" -C "$ROOT" --exclude '__pycache__' --exclude '*.egg-info' \
  classical/src classical/configs classical/data/manifest.parquet \
  modern/src modern/configs modern/scripts modern/requirements-kaggle.txt modern/results/t3/dryrun_ids.txt modern/results/t4 modern/data/clip_info.parquet
if tar -xzOf "$OUT/code.tar.gz" | grep -aE 'KGAT_[A-Za-z0-9]{8}|hf_[A-Za-z0-9]{30}' >/dev/null; then
  echo "token-like string found in bundle; aborting" >&2; rm -f "$OUT/code.tar.gz"; exit 1
fi
ls -la "$OUT/code.tar.gz"
