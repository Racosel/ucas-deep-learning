#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

ROOT_DIR="$(cd .. && pwd)"
LOCAL_SITE="$ROOT_DIR/.pyuser/lib/python3.10/site-packages"
if [ -d "$LOCAL_SITE" ]; then
  export PYTHONPATH="$LOCAL_SITE${PYTHONPATH:+:$PYTHONPATH}"
fi

# Profiles:
#   smoke: quick pipeline check
#   cpu:   practical CPU training on a subset
#   full:  full NiuTrans sample training; uses CUDA when available
#   boost: larger vocab and longer full-data training for higher BLEU
PROFILE="${PROFILE:-cpu}"

case "$PROFILE" in
  smoke)
    MAX_TRAIN="${MAX_TRAIN:-128}"
    MAX_DEV="${MAX_DEV:-16}"
    EPOCHS="${EPOCHS:-1}"
    BATCH_SIZE="${BATCH_SIZE:-8}"
    OUT="${OUT:-runs/nmt_smoke.pt}"
    ;;
  cpu)
    MAX_TRAIN="${MAX_TRAIN:-20000}"
    MAX_DEV="${MAX_DEV:-400}"
    EPOCHS="${EPOCHS:-10}"
    BATCH_SIZE="${BATCH_SIZE:-16}"
    OUT="${OUT:-runs/nmt_cpu.pt}"
    ;;
  full)
    MAX_TRAIN="${MAX_TRAIN:-}"
    MAX_DEV="${MAX_DEV:-400}"
    EPOCHS="${EPOCHS:-30}"
    BATCH_SIZE="${BATCH_SIZE:-32}"
    OUT="${OUT:-runs/nmt.pt}"
    ;;
  boost)
    MAX_TRAIN="${MAX_TRAIN:-}"
    MAX_DEV="${MAX_DEV:-400}"
    EPOCHS="${EPOCHS:-50}"
    BATCH_SIZE="${BATCH_SIZE:-32}"
    OUT="${OUT:-runs/nmt_boost.pt}"
    MIN_FREQ="${MIN_FREQ:-1}"
    MAX_VOCAB="${MAX_VOCAB:-80000}"
    ;;
  *)
    echo "Unknown PROFILE=$PROFILE, expected smoke/cpu/full/boost" >&2
    exit 2
    ;;
esac

DEVICE="${DEVICE:-auto}"
LR="${LR:-0.0003}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.1}"
MIN_FREQ="${MIN_FREQ:-2}"
MAX_VOCAB="${MAX_VOCAB:-50000}"
MAX_SRC_LEN="${MAX_SRC_LEN:-80}"
MAX_TGT_LEN="${MAX_TGT_LEN:-90}"

ARGS=(
  --train-src data/niutrans_sample/TM-training-set/chinese.txt
  --train-tgt data/niutrans_sample/TM-training-set/english.txt
  --dev-paired data/niutrans_sample/Dev-set/Niu.dev.txt
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --lr "$LR"
  --label-smoothing "$LABEL_SMOOTHING"
  --device "$DEVICE"
  --min-freq "$MIN_FREQ"
  --max-vocab "$MAX_VOCAB"
  --max-src-len "$MAX_SRC_LEN"
  --max-tgt-len "$MAX_TGT_LEN"
  --out "$OUT"
)

if [ -n "$MAX_TRAIN" ]; then
  ARGS+=(--max-train "$MAX_TRAIN")
fi
if [ -n "$MAX_DEV" ]; then
  ARGS+=(--max-dev "$MAX_DEV")
fi

echo "PROFILE=$PROFILE DEVICE=$DEVICE OUT=$OUT"
python3 train.py "${ARGS[@]}"
