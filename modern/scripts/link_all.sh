#!/usr/bin/env bash
# One embedding root for training: symlinks to every COMPLETE shard of jobs A, R (retry) and B (no .kaggle-partial).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=modern/data/embeddings/t4/all
for ev in facebook__dinov2-small/std facebook__dinov2-small/qeq openai__clip-vit-base-patch16/std openai__clip-vit-base-patch16/qeq; do
  mkdir -p "$OUT/$ev"
  for J in A A_fix R B B2; do
    for f in modern/data/embeddings/t4/$J/out/$ev/*.npz; do
      [ -e "$f" ] || continue
      [ -e "$f.kaggle-partial" ] && continue
      case "$f" in *.tmp.npz) continue;; esac          # half-written shard of a killed process
      ln -sf "$PWD/$f" "$OUT/$ev/${J}_$(basename "$f")"
    done
  done
  echo "$ev: $(ls "$OUT/$ev" | wc -l) shards"
done
