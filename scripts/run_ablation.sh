#!/usr/bin/env bash
# Ablation: every variant on both datasets, same settings as GC-Mamba.
# Run from the repository root:  bash scripts/run_ablation.sh
set -e
for dataset in IEMOCAP MELD; do
  for variant in mamba graph parallel serial gsel gcond; do
    python main.py --dataset "$dataset" --variant "$variant" 2>&1 | tee "results/${dataset}_${variant}.log"
  done
done
