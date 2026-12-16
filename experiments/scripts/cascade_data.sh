#!/bin/bash
# Problem sets of the model-cascade setting (online_settings.tex 4.2), to the Mac; 6.9 MB in all.
# Both are MIT licensed. Run from the repository root, after the author has approved the downloads:
#   bash experiments/scripts/cascade_data.sh
set -euo pipefail
OUT=${OUT:-experiments/runs/cascade_data}
HF=https://huggingface.co/datasets
GSM=openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main
PRO=TIGER-Lab/MMLU-Pro/resolve/b189ec765aa7ed75c8acfea42df31fdae71f97be/data
get() {  # url, file, size in bytes
  mkdir -p "$(dirname "$OUT/$2")"
  [ -f "$OUT/$2" ] || curl -sS -f -L -o "$OUT/$2.part" "$HF/$1"
  [ -f "$OUT/$2" ] || mv "$OUT/$2.part" "$OUT/$2"
  size=$(wc -c < "$OUT/$2" | tr -d ' ')
  [ "$size" = "$3" ] || { echo "$2 has $size bytes, expected $3"; exit 1; }
  echo "$2 $size bytes ok"
}
get $GSM/train-00000-of-00001.parquet gsm8k/train-00000-of-00001.parquet 2306545
get $GSM/test-00000-of-00001.parquet gsm8k/test-00000-of-00001.parquet 419088
get $PRO/test-00000-of-00001.parquet mmlu_pro/test-00000-of-00001.parquet 4144185
get $PRO/validation-00000-of-00001.parquet mmlu_pro/validation-00000-of-00001.parquet 42857
