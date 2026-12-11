import os
import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from training.CustomizedDataset import CustomizedDataset, DialogueCollator, load_erc_data, MODALITIES
from training.architecture import GCMamba
from training.graph_builder import num_relations
from ultis import *

# Defaults below are the settings used for the reported results; every one can be
# changed from the command line, e.g.  python main.py --dataset MELD --variant gcond
DATASET_DEFAULTS = {
    "IEMOCAP": dict(data="IEMOCAP_features.pkl", roberta="iemocap_features_roberta.pkl",
                    audio="IEMOCAP_wavlm_l6_12.npz", text="IEMOCAP_text_crossfit.npz",
                    lr=5e-4, aux_lambda=0.3,
                    window=10,          # graph edges to utterances within +/- window
                    ema_decay=0.99,     # ~7 steps/epoch -> averages over ~15 epochs
                    hidden_dim=128),
    "MELD": dict(data="MELD_features_raw1.pkl", roberta="meld_features_roberta.pkl",
                 audio="MELD_wavlm_l6_12.npz", text="MELD_text_crossfit.npz",
                 lr=2e-4, aux_lambda=0.5,
                 window=6,              # MELD dialogues are short, so a smaller graph window
                 ema_decay=0.999,       # ~65 steps/epoch -> averages over ~15 epochs
                 hidden_dim=256),       # ~10x more training dialogues than IEMOCAP
}
VARIANTS = ["gcond", "gsel", "serial", "parallel", "graph", "mamba"]

parser = argparse.ArgumentParser(description="Train and test GC-Mamba")
parser.add_argument("--dataset", default="IEMOCAP", choices=list(DATASET_DEFAULTS))
parser.add_argument("--variant", default="gcond", choices=VARIANTS,
                    help="gcond = GC-Mamba; the others are the ablation variants")
parser.add_argument("--feature_dir", default="feature", help="folder with the feature files")
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--patience", type=int, default=15)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--lr", type=float, default=None, help="default: 5e-4 IEMOCAP, 2e-4 MELD")
parser.add_argument("--aux_lambda", type=float, default=None, help="default: 0.3 IEMOCAP, 0.5 MELD")
parser.add_argument("--window", type=int, default=None, help="default: 10 IEMOCAP, 6 MELD")
parser.add_argument("--ema_decay", type=float, default=None,
                    help="default: 0.99 IEMOCAP, 0.999 MELD; 0 turns EMA off")
parser.add_argument("--hidden_dim", type=int, default=None, help="default: 128 IEMOCAP, 256 MELD")
parser.add_argument("--layers", type=int, default=2)
parser.add_argument("--dropout", type=float, default=0.4)
parser.add_argument("--modality_dropout", type=float, default=0.3)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--no_probes", action="store_true", help="skip the modality / graph-state probes")
args = parser.parse_args()

cfg = DATASET_DEFAULTS[args.dataset]
DATASET_NAME = args.dataset
VARIANT = args.variant
DATA_PATH = os.path.join(args.feature_dir, cfg["data"])
ROBERTA_PATH = os.path.join(args.feature_dir, cfg["roberta"])
AUDIO_PATH = os.path.join(args.feature_dir, cfg["audio"])
TEXT_PATH = os.path.join(args.feature_dir, cfg["text"])
LEARNING_RATE = cfg["lr"] if args.lr is None else args.lr
AUX_LAMBDA = cfg["aux_lambda"] if args.aux_lambda is None else args.aux_lambda
WINDOW = cfg["window"] if args.window is None else args.window
EMA_DECAY = cfg["ema_decay"] if args.ema_decay is None else args.ema_decay
BATCH_SIZE = args.batch_size
NUM_EPOCHS = args.epochs
PATIENCE = args.patience
WEIGHT_DECAY = args.weight_decay
HIDDEN_DIM = cfg["hidden_dim"] if args.hidden_dim is None else args.hidden_dim
NUM_LAYERS = args.layers
DROPOUT = args.dropout
MODALITY_DROPOUT = args.modality_dropout
SEEDS = args.seeds
RUN_PROBES = not args.no_probes

missing = [p for p in (DATA_PATH, ROBERTA_PATH, AUDIO_PATH, TEXT_PATH) if not os.path.isfile(p)]
if missing:
    sys.exit("Missing feature files:\n  " + "\n  ".join(missing) +
             "\nPut them in --feature_dir (default: feature/); the audio and text features are built with "
             "feature_extract/ and fine-tuning/RoBERTa_context.py.")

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
