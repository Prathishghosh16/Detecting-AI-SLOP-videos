#!/usr/bin/env bash
# Overnight training queue (T7-T10, trimmed plan). Two lanes in parallel, folds balanced across lanes; every
# train_fold call is resumable (finished fold/seed dirs are skipped), so rerunning a stage continues it.
#   overnight.sh <stage>     stages: std | cf | qeq | clip | loc
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python; EMB=modern/data/embeddings/t4/all; LOG=modern/results/runs/logs; mkdir -p "$LOG"
FP=$($PY -c "import pandas as pd; d=pd.read_parquet('modern/data/clip_info.parquet'); print(' '.join(sorted(d[(d.dataset=='fakeparts')&(d.label_clip=='fake')&(d.role=='main')].generator_or_method.unique())))")
GV=$($PY -c "import pandas as pd; d=pd.read_parquet('modern/data/clip_info.parquet'); print(' '.join(sorted(d[(d.dataset=='genvideo')&(d.label_clip=='fake')].generator_or_method.unique())))")
read -ra FPA <<< "$FP"; read -ra GVA <<< "$GV"
lane() {  # lane <0|1> <args...> : every other fold of each dataset
  local L=$1; shift
  local f=() g=()
  for i in "${!FPA[@]}"; do (( i % 2 == L )) && f+=("${FPA[$i]}"); done
  for i in "${!GVA[@]}"; do (( i % 2 == L )) && g+=("${GVA[$i]}"); done
  $PY modern/scripts/train_fold.py --emb $EMB --dataset fakeparts --folds "${f[@]}" "$@"
  $PY modern/scripts/train_fold.py --emb $EMB --dataset genvideo  --folds "${g[@]}" "$@"
}
prep() {  # prep <encoder> <variant> : build the sketch caches ONCE before two lanes read them (no race)
  $PY -c "
import modern, pandas as pd
from pathlib import Path
from modern.data import sequences as S
info = pd.read_parquet('modern/data/clip_info.parquet').set_index('video_id')
for ds in ('fakeparts', 'genvideo'):
    ids = info[(info.dataset == ds) & (info.role == 'main')].index
    S.load_embeddings(Path('$EMB'), '$1', '$2', ids=ids, sketch_cache=Path('modern/data/cache') / ('$1'.replace('/', '__') + '_$2_' + ds + '_sketch.npy'))
print('cache ready: $1 $2')"
}
run2() {  # run2 <name> <args...> : both lanes in parallel, wait
  local N=$1; shift
  lane 0 "$@" > "$LOG/${N}_lane0.log" 2>&1 & local p0=$!
  lane 1 "$@" > "$LOG/${N}_lane1.log" 2>&1 & local p1=$!
  wait $p0 $p1
  echo "$(date) stage part $N done"
}
case "$1" in
  std)  prep facebook/dinov2-small std; run2 tcn --head tcn; run2 transformer --head transformer; run2 probe --head probe ;;
  cf)   prep facebook/dinov2-small std; run2 tcn_cf --head tcn --fusion early ;;
  qeq)  prep facebook/dinov2-small qeq; run2 tcn_qeq --head tcn --variant qeq ;;
  clip) prep openai/clip-vit-base-patch16 std; run2 tcn_clip --head tcn --encoder openai/clip-vit-base-patch16 ;;
  loc)  for h in "tcn" "transformer" "tcn --fusion early"; do
          $PY modern/scripts/train_fold.py --emb $EMB --dataset fakeparts --split standard --head $h > "$LOG/loc_${h// /_}.log" 2>&1
        done
        for d in modern/results/runs/fakeparts/facebook__dinov2-small/std/*/ALL/seed0; do
          $PY modern/scripts/localise.py modern --run "$d" --emb $EMB > "$d/localise.log" 2>&1
        done ;;
esac
echo "$(date) STAGE $1 DONE"
