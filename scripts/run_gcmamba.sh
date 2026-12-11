#!/usr/bin/env bash
# GC-Mamba with the settings of the reported results (5 seeds each).
# Run from the repository root:  bash scripts/run_gcmamba.sh
set -e
python main.py --dataset IEMOCAP --variant gcond 2>&1 | tee results/IEMOCAP_gcond.log
python main.py --dataset MELD    --variant gcond 2>&1 | tee results/MELD_gcond.log
