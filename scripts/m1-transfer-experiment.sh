#!/usr/bin/env bash
# Transfer-learning check of the M1 gate (PRD 9.3): signer-independent cross-validation
# of the isolated-sign model with and without ASL pretraining.
#
# Usage: scripts/m1-transfer-experiment.sh DATA_ROOT GISLR_ZIP WORK_DIR
#   DATA_ROOT  data root with manifest.jsonl and reports/audit.json (finsl import, audit)
#   GISLR_ZIP  the Google Isolated Sign Language Recognition competition zip (or directory)
#   WORK_DIR   output directory: stores, backbone, runs, cv-results.json
# Environment: CACHE (landmark cache, default DATA_ROOT/../cache), SEEDS (default "0 1 2"),
#   CV_CONFIG / PRETRAIN_CONFIG (training settings, default configs/m1-*.yaml).
#
# Every step resumes: a finished store, backbone or run is not recomputed.
set -euo pipefail
ROOT=${1:?data root}; GISLR=${2:?GISLR zip}; WORK=${3:?work dir}
CACHE=${CACHE:-$(dirname "$ROOT")/cache}
SEEDS=${SEEDS:-"0 1 2"}
HERE=$(cd "$(dirname "$0")/.." && pwd)
CV_CONFIG=${CV_CONFIG:-$HERE/configs/m1-cv.yaml}
PRETRAIN_CONFIG=${PRETRAIN_CONFIG:-$HERE/configs/m1-pretrain.yaml}
mkdir -p "$WORK"
seed_args=(); for s in $SEEDS; do seed_args+=(--seed "$s"); done

[ -f "$WORK/store-corpus/store.json" ] || \
  finsl model store corpus --manifest "$ROOT/manifest.jsonl" --cache "$CACHE" \
    --out "$WORK/store-corpus" > "$WORK/store-corpus.json"
[ -f "$WORK/store-gislr/store.json" ] || \
  finsl model store gislr --source "$GISLR" --reference-store "$WORK/store-corpus" \
    --out "$WORK/store-gislr" > "$WORK/store-gislr.json"
[ -f "$WORK/pretrain/backbone.pt" ] || \
  finsl model pretrain --store "$WORK/store-gislr" --train-config "$PRETRAIN_CONFIG" \
    --out "$WORK/pretrain" > "$WORK/pretrain.json"
finsl model cv --store "$WORK/store-corpus" --audit "$ROOT/reports/audit.json" \
  --train-config "$CV_CONFIG" --backbone "$WORK/pretrain/backbone.pt" \
  "${seed_args[@]}" --out "$WORK/cv" > /dev/null
finsl model summarise --store "$WORK/store-corpus" --audit "$ROOT/reports/audit.json" \
  --train-config "$CV_CONFIG" "${seed_args[@]}" --out "$WORK/cv" > /dev/null
finsl check transfer --results "$WORK/cv/cv-results.json" --out "$ROOT/reports/transfer.json"
