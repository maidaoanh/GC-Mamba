#!/usr/bin/env bash
# Builds the audio and text features from the raw datasets (a GPU is recommended).
# Usage:  bash scripts/extract_features.sh /path/to/IEMOCAP_full_release /path/to/MELD.Raw
set -e
IEMOCAP_ROOT=${1:?give the IEMOCAP_full_release folder}
MELD_ROOT=${2:?give the MELD.Raw folder}
python feature_extract/WavLM_IEMOCAP.py --wav_root "$IEMOCAP_ROOT"
python feature_extract/WavLM_MELD.py --raw_root "$MELD_ROOT"
python fine-tuning/RoBERTa_context.py --dataset IEMOCAP
python fine-tuning/RoBERTa_context.py --dataset MELD
