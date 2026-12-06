import warnings
warnings.filterwarnings('ignore')

import os
import glob
import pickle
import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModel
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATA_PATH = "feature/IEMOCAP_features.pkl"          # MMGCN pickle: dialogue -> utterance ids
WAV_ROOT = "/kaggle/input/iemocapfullrelease"       # IEMOCAP_full_release folder
OUTPUT_PATH = "feature/IEMOCAP_wavlm_l6_12.npz"
MODEL_NAME = "microsoft/wavlm-large"
FIRST_LAYER, LAST_LAYER = 6, 12                     # hidden_states indices (0 = CNN output)
MAX_SECONDS = 40

# frozen model: WavLM never sees the emotion labels
FEATURE_EXTRACTOR = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
AUDIO_MODEL = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()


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
    # mean over time for every layer, then mean over layers 6..12
    layers = [h[0].float().mean(0) for h in hidden_states[FIRST_LAYER:LAST_LAYER + 1]]
    return torch.stack(layers).mean(0).cpu().numpy()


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
