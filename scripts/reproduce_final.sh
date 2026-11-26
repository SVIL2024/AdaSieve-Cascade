#!/usr/bin/env bash
set -euo pipefail

# Point VAD_DATA_ROOT to the directory containing EDSS-style list/ CSVs and CLIP features.
: "${VAD_DATA_ROOT:?Set VAD_DATA_ROOT before running this script}"

python cascade.py --dataset ucf --mode strat --budget 0.5 \
  --pilot-context 4 --smooth 21 --beta-list=-1 --eval-only \
  --ckpt best_cascade_ucf_focus256_lr1e3_ucf_strat_0.5.pt

python cascade.py --dataset xd --mode strat --budget 0.5 \
  --pilot-context 4 --use-sem --smooth 11 --beta-list=-1 --eval-only \
  --ckpt best_cascade_xd_focus256_lr8e4_xd_strat_0.5.pt
