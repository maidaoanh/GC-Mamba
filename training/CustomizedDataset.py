import pickle
import numpy as np
import torch
from torch.utils.data import Dataset

from training.graph_builder import build_dialogue_graph, NUM_INTRA_RELATIONS

MODALITIES = ('audio', 'text', 'video')
IEMOCAP_LABELS = ['happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated']
MELD_LABELS = ['neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger']


def load_erc_data(data_path, roberta_path, dataset_name, audio_path=None, text_path=None, feat_norm=True):
    """
    data_path    : MMGCN feature pickle (speakers, labels, audio, text, video of every dialogue)
    roberta_path : COSMIC RoBERTa pickle, used for the train / valid / test split
    audio_path   : npz {dialogue id: N x D} replacing the audio features (WavLM)
    text_path    : npz {dialogue id: N x D} replacing the text features (context RoBERTa)
    """
    with open(data_path, 'rb') as f:
        vids, spk, lab, text, audio, visual, _, train_vid, test_vid = pickle.load(f, encoding='latin1')[:9]
    with open(roberta_path, 'rb') as f:
        r = pickle.load(f, encoding='latin1')
    if dataset_name == 'IEMOCAP':
        layers, (tr, te, va) = r[2:6], r[7:10]
        label_names = IEMOCAP_LABELS
    else:
        layers, (tr, te, va) = r[3:7], r[8:11]
        label_names = MELD_LABELS

    dialogues = {}
    for v in list(train_vid) + list(test_vid):
        speakers = [int(np.argmax(x)) if not isinstance(x, str) else x for x in spk[v]]
        dialogues[v] = {
            'speakers': speakers,
            'labels': [int(x) for x in lab[v]],
            'audio': np.asarray(audio[v], dtype=np.float32),
            # COSMIC RoBERTa: mean of the 4 layer features
            'text': np.mean([np.asarray(l[v], dtype=np.float32) for l in layers], 0),
            'video': np.asarray(visual[v], dtype=np.float32),
        }
    assert set(tr) | set(va) == set(train_vid) and set(te) == set(test_vid)

    if audio_path is not None:
        replace_features(dialogues, audio_path, 'audio')
    if text_path is not None:
        replace_features(dialogues, text_path, 'text')

    data = {'dialogues': dialogues, 'train': sorted(tr), 'valid': sorted(va), 'test': sorted(te),
            'num_classes': len(label_names), 'label_names': label_names}
    if feat_norm:
        normalize_features(data)

    d0 = dialogues[data['train'][0]]
    print(f"{dataset_name}: {len(tr)} train / {len(va)} valid / {len(te)} test dialogues | "
          f"audio {d0['audio'].shape[1]}, text {d0['text'].shape[1]}, video {d0['video'].shape[1]}")
    return data


def replace_features(dialogues, path, modality):
    z = np.load(path)
    for v, d in dialogues.items():
        x = z[str(v)].astype(np.float32)
        assert len(x) == len(d[modality]), v
        d[modality] = x
    print(f"{modality} features <- {path}")


def normalize_features(data, eps=1e-3):
    # z-score every dimension with train statistics only
    D = data['dialogues']
    for m in MODALITIES:
        x = np.concatenate([D[i][m] for i in data['train']], 0)
        mu, sd = x.mean(0), np.maximum(x.std(0), eps)
        for d in D.values():
            d[m] = ((d[m] - mu) / sd).astype(np.float32)


class CustomizedDataset(Dataset):
    def __init__(self, data, split):
        super(CustomizedDataset, self).__init__()
        self.items = [(v, data['dialogues'][v]) for v in data[split]]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class DialogueCollator:
    """Pads a list of dialogues and batches their graphs (node ids are shifted per dialogue)."""

    def __init__(self, modalities=MODALITIES, window_past=10, window_future=10):
        self.modalities = modalities
        self.window_past = window_past
        self.window_future = window_future
        self.cache = {}

    def get_graph(self, did, speakers):
        if did not in self.cache:
            self.cache[did] = build_dialogue_graph(speakers, len(self.modalities),
                                                   self.window_past, self.window_future)
        return self.cache[did]

    def __call__(self, items):
        M = len(self.modalities)
        lens = [len(d['labels']) for _, d in items]
        B, L = len(items), max(lens)
        batch = {
            'mask': torch.zeros(B, L, dtype=torch.bool),
            'labels': torch.full((B, L), -1, dtype=torch.long),
            'speakers': torch.zeros(B, L, dtype=torch.long),
            'rev_idx': torch.arange(L).repeat(B, 1),
            'node_index': torch.full((B, M, L), -1, dtype=torch.long),
            'ids': [did for did, _ in items],
        }
        feats = {m: torch.zeros(B, L, items[0][1][m].shape[1]) for m in self.modalities}
        src_all, dst_all, rel_all = [], [], []
        base = 0
        for b, (did, d) in enumerate(items):
            n = lens[b]
            batch['mask'][b, :n] = True
            batch['labels'][b, :n] = torch.tensor(d['labels'])
            # speakers -> 0..S-1 in order of first appearance
            ids = {}
            batch['speakers'][b, :n] = torch.tensor([ids.setdefault(s, len(ids)) for s in d['speakers']])
            batch['rev_idx'][b, :n] = torch.arange(n - 1, -1, -1)
            for m in self.modalities:
                feats[m][b, :n] = torch.as_tensor(d[m])

            src, dst, rel = self.get_graph(did, d['speakers'])
            src_all += [base + s for s in src]
            dst_all += [base + t for t in dst]
            rel_all += rel
            for k in range(M):
                batch['node_index'][b, k, :n] = base + k * n + torch.arange(n)
            base += M * n

        batch['feats'] = feats
        batch['num_nodes'] = base
        batch['edge_src'] = torch.tensor(src_all, dtype=torch.long)
        batch['edge_dst'] = torch.tensor(dst_all, dtype=torch.long)
        batch['edge_rel'] = torch.tensor(rel_all, dtype=torch.long)
        batch['edge_is_cross'] = batch['edge_rel'] >= NUM_INTRA_RELATIONS * M
        return batch


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        elif isinstance(v, dict):
            out[k] = {kk: vv.to(device) for kk, vv in v.items()}
        else:
            out[k] = v
    return out
