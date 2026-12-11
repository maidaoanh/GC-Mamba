import warnings
warnings.filterwarnings('ignore')

import os
import glob
import argparse
import pickle
import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModel
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

parser = argparse.ArgumentParser(description="Frozen WavLM-Large features (layers 6-12) for IEMOCAP")
parser.add_argument("--wav_root", required=True,
                    help="IEMOCAP_full_release folder (contains Session1/sentences/wav/...)")
parser.add_argument("--data", default="feature/IEMOCAP_features.pkl")
parser.add_argument("--output", default="feature/IEMOCAP_wavlm_l6_12.npz")
args = parser.parse_args()

DATA_PATH = args.data
WAV_ROOT = args.wav_root
OUTPUT_PATH = args.output
MODEL_NAME = "microsoft/wavlm-large"
FIRST_LAYER, LAST_LAYER = 6, 12
MAX_SECONDS = 40

# ==================== Models ====================
FEATURE_EXTRACTOR = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
AUDIO_MODEL = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()


# ==================== Utility Functions ====================
def index_wavs(root):
    index = {}
    for p in glob.glob(os.path.join(root, '**', 'sentences', 'wav', '*', '*.wav'), recursive=True):
        index.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    return index


def extract_audio_features(wav_path):
    wav, sr = sf.read(wav_path, dtype='float32')
    if wav.ndim > 1:
        wav = wav.mean(1)
    assert sr == 16000, (wav_path, sr)
    wav = wav[:int(MAX_SECONDS * sr)]

    x = FEATURE_EXTRACTOR(wav, sampling_rate=sr, return_tensors='pt').input_values.to(device)
    with torch.inference_mode():
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            hidden_states = AUDIO_MODEL(x, output_hidden_states=True).hidden_states
    layers = [h[0].float().mean(0) for h in hidden_states[FIRST_LAYER:LAST_LAYER + 1]]
    return torch.stack(layers).mean(0).cpu().numpy()


# ==================== Main ====================
def main():
    videoIDs = pickle.load(open(DATA_PATH, 'rb'), encoding='latin1')[0]
    index = index_wavs(WAV_ROOT)
    print(f"{len(videoIDs)} dialogues, {len(index)} wav files found")
    missing = [u for utterances in videoIDs.values() for u in utterances if u not in index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} wav files not found under {WAV_ROOT}, e.g. {missing[:5]}")

    features = {}
    for dialogue, utterances in tqdm(videoIDs.items(), desc="IEMOCAP WavLM"):
        features[str(dialogue)] = np.stack([extract_audio_features(index[u]) for u in utterances]).astype(np.float16)

    np.savez(OUTPUT_PATH, **features)
    print(f"Features saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
