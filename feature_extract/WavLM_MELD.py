import warnings
warnings.filterwarnings('ignore')

import os
import re
import argparse
import glob
import pickle
import subprocess
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

parser = argparse.ArgumentParser(description="Frozen WavLM-Large features (layers 6-12) for MELD")
parser.add_argument("--raw_root", required=True,
                    help="MELD.Raw folder with the train / dev / test mp4 clips")
parser.add_argument("--data", default="feature/MELD_features_raw1.pkl")
parser.add_argument("--output", default="feature/MELD_wavlm_l6_12.npz")
args = parser.parse_args()

DATA_PATH = args.data
RAW_ROOT = args.raw_root
OUTPUT_PATH = args.output
MODEL_NAME = "microsoft/wavlm-large"
FIRST_LAYER, LAST_LAYER = 6, 12
MAX_SECONDS = 30

FEATURE_EXTRACTOR = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
AUDIO_MODEL = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()


def index_clips(root):
    index = {}
    for p in glob.glob(os.path.join(root, '**', '*.mp4'), recursive=True):
        name = os.path.basename(p)
        m = re.fullmatch(r'dia(\d+)_utt(\d+)\.mp4', name)
        if not m or name.startswith('._'):
            continue
        low = p.lower()
        split = 'test' if 'test' in low else 'dev' if 'dev' in low else 'train' if 'train' in low else None
        if split:
            index.setdefault((split, int(m.group(1)), int(m.group(2))), p)
    return index


def clip_key(dialogue, utterance):
    # MMGCN numbering: train = D, dev = D + 1039, test = D + 1153
    dialogue = int(dialogue)
    if dialogue >= 1153:
        return ('test', dialogue - 1153, int(utterance))
    if dialogue >= 1039:
        return ('dev', dialogue - 1039, int(utterance))
    return ('train', dialogue, int(utterance))


def load_audio(path):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-i', path, '-ac', '1', '-ar', '16000',
                          '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()[:int(MAX_SECONDS * 16000)]


def extract_audio_features(path):
    try:
        wav = load_audio(path)
        if len(wav) < 1600:
            return None
        x = FEATURE_EXTRACTOR(wav, sampling_rate=16000, return_tensors='pt').input_values.to(device)
        with torch.inference_mode():
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                hidden_states = AUDIO_MODEL(x, output_hidden_states=True).hidden_states
        layers = [h[0].float().mean(0) for h in hidden_states[FIRST_LAYER:LAST_LAYER + 1]]
        return torch.stack(layers).mean(0).cpu().numpy()
    except Exception as e:
        print(f"Error extracting audio features from {path}: {e}")
        return None


def main():
    videoIDs = pickle.load(open(DATA_PATH, 'rb'), encoding='latin1')[0]
    index = index_clips(RAW_ROOT)
    print(f"{len(videoIDs)} dialogues, {len(index)} clips found")

    features, missing = {}, []
    for dialogue in tqdm(sorted(videoIDs, key=int), desc="MELD WavLM"):
        rows = []
        for utterance in videoIDs[dialogue]:
            path = index.get(clip_key(dialogue, utterance))
            v = extract_audio_features(path) if path else None
            if v is None:   # missing or broken clip
                missing.append((dialogue, utterance))
                v = np.zeros(1024, np.float32)
            rows.append(v)
        features[str(dialogue)] = np.stack(rows).astype(np.float16)

    print(f"{len(missing)} utterances without audio: {missing[:20]}")
    np.savez(OUTPUT_PATH, **features)
    print(f"Features saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
