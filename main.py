import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from training.CustomizedDataset import CustomizedDataset, DialogueCollator, load_erc_data, MODALITIES
from training.architecture import GCMamba
from training.graph_builder import num_relations
from ultis import *

DATASET_NAME = "IEMOCAP"     # "IEMOCAP" | "MELD"
VARIANT = "gcond"            # gcond (GC-Mamba) | gsel | serial | parallel | graph | mamba

if DATASET_NAME == "IEMOCAP":
    DATA_PATH = "feature/IEMOCAP_features.pkl"
    ROBERTA_PATH = "feature/iemocap_features_roberta.pkl"
    AUDIO_PATH = "feature/IEMOCAP_wavlm_l6_12.npz"
    TEXT_PATH = "feature/IEMOCAP_text_crossfit.npz"
    LEARNING_RATE = 5e-4
    AUX_LAMBDA = 0.3
    WINDOW = 10              # graph edges to utterances within +/- WINDOW
    EMA_DECAY = 0.99         # ~7 steps/epoch -> averages over ~15 epochs
else:
    DATA_PATH = "feature/MELD_features_raw1.pkl"
    ROBERTA_PATH = "feature/meld_features_roberta.pkl"
    AUDIO_PATH = "feature/MELD_wavlm_l6_12.npz"
    TEXT_PATH = "feature/MELD_text_crossfit.npz"
    LEARNING_RATE = 2e-4
    AUX_LAMBDA = 0.5
    WINDOW = 6               # MELD dialogues are short, so a smaller graph window
    EMA_DECAY = 0.999        # ~65 steps/epoch -> averages over ~15 epochs

BATCH_SIZE = 16
NUM_EPOCHS = 60
PATIENCE = 15
WEIGHT_DECAY = 1e-4
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.4
MODALITY_DROPOUT = 0.3
SEEDS = [0, 1, 2, 3, 4]
RUN_PROBES = True

os.makedirs("saved_models", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("figure", exist_ok=True)
TAG = VARIANT

data = load_erc_data(DATA_PATH, ROBERTA_PATH, DATASET_NAME, AUDIO_PATH, TEXT_PATH, feat_norm=True)
train_dataset = CustomizedDataset(data, 'train')
val_dataset = CustomizedDataset(data, 'valid')
test_dataset = CustomizedDataset(data, 'test')
collator = DialogueCollator(MODALITIES, window_past=WINDOW, window_future=WINDOW)
in_dims = {m: train_dataset[0][1][m].shape[1] for m in MODALITIES}

runs = []
for seed in SEEDS:
    print(f"\n========== {DATASET_NAME} | {VARIANT} | window {WINDOW} | seed {seed} ==========")
    set_seed(seed)

    def make_loader(dataset, shuffle):
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collator, generator=g)

    train_loader = make_loader(train_dataset, True)
    val_loader = make_loader(val_dataset, False)
    test_loader = make_loader(test_dataset, False)

    model = GCMamba(
        in_dims,
        num_classes=data['num_classes'],
        num_relations=num_relations(len(MODALITIES)),
        variant=VARIANT,
        d=HIDDEN_DIM,
        layers=NUM_LAYERS,
        dropout=DROPOUT,
        modality_dropout=MODALITY_DROPOUT
    ).to(device)
    print_model_parameters(model)

    save_path = f"saved_models/{DATASET_NAME}_{TAG}_seed{seed}.pt"
    best = train_and_evaluate(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_epochs=NUM_EPOCHS,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        aux_lambda=AUX_LAMBDA,
        ema_decay=EMA_DECAY,
        save_path=save_path
    )

    run = {'seed': seed, 'epoch': best['epoch'], 'valid_wf1': best['valid']['wf1'],
           'test': {k: best['test'][k] for k in ('wa', 'ua', 'mf1', 'wf1')},
           'test_prob': best['test']['prob'], 'y_true': best['test']['y_true']}
    if RUN_PROBES:
        run['probe'] = run_probes(model, test_loader, MODALITIES)
    runs.append(run)

    plot_confusion(best['test']['y_true'], best['test']['y_pred'], data['label_names'],
                   f"{DATASET_NAME} - GC-Mamba (seed {seed})", f"figure/confusion_{DATASET_NAME}_{TAG}_seed{seed}.png")
    print("=" * 50)

# ---- summary over seeds ----
print(f"\n{DATASET_NAME} | {VARIANT} | {len(runs)} seeds")
for key in ('wa', 'ua', 'mf1', 'wf1'):
    v = np.array([r['test'][key] for r in runs])
    print(f"Test {key.upper():4s}: {v.mean():.2f} ± {v.std():.2f}")

ens_wa, ens_ua, ens_mf1, ens_wf1 = soft_vote([r['test_prob'] for r in runs], runs[0]['y_true'])
print(f"Soft-vote ensemble of {len(runs)} seeds - WA: {ens_wa:.2f}, UA: {ens_ua:.2f}, WF1: {ens_wf1:.2f}")
print("=" * 50)

with open(f"results/{DATASET_NAME}_{TAG}.json", "w") as f:
    json.dump({'dataset': DATASET_NAME, 'variant': VARIANT, 'window': WINDOW, 'ema_decay': EMA_DECAY, 'runs': runs,
               'test_wf1_mean': float(np.mean([r['test']['wf1'] for r in runs])),
               'test_wf1_std': float(np.std([r['test']['wf1'] for r in runs])),
               'ensemble_wf1': ens_wf1}, f, indent=2)
print(f"Results saved to results/{DATASET_NAME}_{TAG}.json")
