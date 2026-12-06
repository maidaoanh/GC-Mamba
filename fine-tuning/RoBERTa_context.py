"""
Context-aware RoBERTa-large text features with 5-fold cross-fitting.

Each utterance is encoded together with its dialogue context:
    <s> past context </s></s> speaker: utterance </s></s> future context </s>
The train dialogues are split into 5 folds. Encoder k is fine-tuned without fold k and exports
the features of fold k only, so the ERC model never sees train features produced by an encoder
that was trained on them. Valid / test features are the mean of the 5 encoders.
Exported vector = mean of the <s> state over the last 4 layers (1024-d).
"""
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATASET_NAME = "IEMOCAP"     # "IEMOCAP" | "MELD"
if DATASET_NAME == "IEMOCAP":
    DATA_PATH = "feature/IEMOCAP_features.pkl"
    ROBERTA_PATH = "feature/iemocap_features_roberta.pkl"
    OUTPUT_PATH = "feature/IEMOCAP_text_crossfit.npz"
    NUM_CLASSES = 6
else:
    DATA_PATH = "feature/MELD_features_raw1.pkl"
    ROBERTA_PATH = "feature/meld_features_roberta.pkl"
    OUTPUT_PATH = "feature/MELD_text_crossfit.npz"
    NUM_CLASSES = 7

MODEL_NAME = "roberta-large"
PAST_UTTERANCES = 8
FUTURE_UTTERANCES = 4
MAX_LENGTH = 256
NUM_EPOCHS = 5
LEARNING_RATE = 1e-5
BATCH_SIZE = 8
GRAD_ACCUM = 2
K_FOLDS = 5
SEED = 0


def load_dialogues():
    data = pickle.load(open(DATA_PATH, 'rb'), encoding='latin1')
    speakers, labels, sentences = data[1], data[2], data[6]
    r = pickle.load(open(ROBERTA_PATH, 'rb'), encoding='latin1')
    train_ids, test_ids, val_ids = r[7:10] if DATASET_NAME == "IEMOCAP" else r[8:11]

    dialogues = {}
    for v in list(train_ids) + list(val_ids) + list(test_ids):
        names = [f'Speaker {x}' if isinstance(x, str) else f'Speaker {int(np.argmax(x))}' for x in speakers[v]]
        dialogues[v] = {'names': names, 'text': [str(s) for s in sentences[v]],
                        'labels': [int(x) for x in labels[v]]}
    return dialogues, sorted(train_ids), sorted(val_ids), sorted(test_ids)


class ContextEncoder:
    """Token ids of an utterance with its past / future context (nearest utterances first)."""

    def __init__(self, tokenizer, dialogues):
        self.tokenizer = tokenizer
        self.dialogues = dialogues
        self.cache = {}

    def utterance(self, v, j):
        if (v, j) not in self.cache:
            d = self.dialogues[v]
            text = f"{d['names'][j]}: {d['text'][j]}"
            self.cache[(v, j)] = self.tokenizer(text, add_special_tokens=False)['input_ids']
        return self.cache[(v, j)]

    def __call__(self, v, i):
        n = len(self.dialogues[v]['text'])
        target = self.utterance(v, i)[:MAX_LENGTH // 2]
        budget = MAX_LENGTH - len(target) - 6
        budget_past = int(budget * 2 / 3)

        past = []
        for j in range(i - 1, max(-1, i - 1 - PAST_UTTERANCES), -1):
            u = self.utterance(v, j)
            if len(u) > budget_past:
                break
            past = u + past
            budget_past -= len(u)

        future = []
        budget_future = budget - len(past)
        for j in range(i + 1, min(n, i + 1 + FUTURE_UTTERANCES)):
            u = self.utterance(v, j)
            if len(u) > budget_future:
                break
            future = future + u
            budget_future -= len(u)

        s, e = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        return [s] + past + [e, e] + target + [e, e] + future + [e]


def make_batches(items, encoder, batch_size, pad_id, shuffle):
    items = list(items)
    if shuffle:
        random.shuffle(items)
    for k in range(0, len(items), batch_size):
        chunk = items[k:k + batch_size]
        seqs = [encoder(v, i) for v, i, _ in chunk]
        L = max(map(len, seqs))
        input_ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            input_ids[r, :len(s)] = torch.tensor(s)
            attention_mask[r, :len(s)] = 1
        yield input_ids, attention_mask, torch.tensor([y for _, _, y in chunk])


def get_items(dialogues, ids):
    return [(v, i, dialogues[v]['labels'][i]) for v in ids for i in range(len(dialogues[v]['labels']))]


def evaluate(model, head, items, encoder, pad_id):
    model.eval()
    head.eval()
    preds, golds = [], []
    with torch.no_grad():
        for input_ids, attention_mask, y in make_batches(items, encoder, 32, pad_id, False):
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                h = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).last_hidden_state[:, 0]
                preds += head(h).argmax(-1).tolist()
            golds += y.tolist()
    return 100 * f1_score(golds, preds, average='weighted')


def fine_tune(dialogues, encoder, pad_id, train_ids, val_ids):
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(model.config.hidden_size, NUM_CLASSES)).to(device)
    train_items, val_items = get_items(dialogues, train_ids), get_items(dialogues, val_ids)

    params = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.01)
    steps = NUM_EPOCHS * (len(train_items) // (BATCH_SIZE * GRAD_ACCUM) + 1)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    best_wf1, best_state = -1, None
    for epoch in range(NUM_EPOCHS):
        model.train()
        head.train()
        total = 0
        for k, (input_ids, attention_mask, y) in enumerate(make_batches(train_items, encoder, BATCH_SIZE, pad_id, True)):
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                h = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).last_hidden_state[:, 0]
                loss = nn.functional.cross_entropy(head(h).float(), y.to(device)) / GRAD_ACCUM
            scaler.scale(loss).backward()
            total += loss.item() * GRAD_ACCUM
            if (k + 1) % GRAD_ACCUM == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        val_wf1 = evaluate(model, head, val_items, encoder, pad_id)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} | Loss: {total / (k + 1):.4f} | Val WF1: {val_wf1:.2f}")
        if val_wf1 > best_wf1:
            best_wf1 = val_wf1
            best_state = {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"Best Val WF1: {best_wf1:.2f}")
    return model


def export_features(model, dialogues, encoder, pad_id, ids):
    model.eval()
    out = {}
    with torch.no_grad():
        for v in ids:
            items = [(v, i, 0) for i in range(len(dialogues[v]['labels']))]
            vecs = []
            for input_ids, attention_mask, _ in make_batches(items, encoder, 32, pad_id, False):
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                    hidden_states = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device),
                                          output_hidden_states=True).hidden_states
                vecs.append(torch.stack([h[:, 0].float() for h in hidden_states[-4:]]).mean(0).cpu())
            out[str(v)] = torch.cat(vecs).numpy()
    return out


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    dialogues, train_ids, val_ids, test_ids = load_dialogues()
    print(f"{DATASET_NAME}: {len(train_ids)} train / {len(val_ids)} valid / {len(test_ids)} test dialogues")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoder = ContextEncoder(tokenizer, dialogues)
    pad_id = tokenizer.pad_token_id

    perm = list(train_ids)
    random.Random(SEED).shuffle(perm)
    folds = [sorted(perm[k::K_FOLDS]) for k in range(K_FOLDS)]

    features, val_test = {}, {}
    for k, held_out in enumerate(folds):
        fit_ids = sorted(set(train_ids) - set(held_out))
        print(f"\nFold {k + 1}/{K_FOLDS}: fine-tune on {len(fit_ids)} dialogues, export {len(held_out)}")
        model = fine_tune(dialogues, encoder, pad_id, fit_ids, val_ids)
        # out-of-fold features for the held-out train dialogues
        for v, x in export_features(model, dialogues, encoder, pad_id, held_out).items():
            features[v] = x.astype(np.float16)
        # valid / test: mean of the K encoders
        for v, x in export_features(model, dialogues, encoder, pad_id, val_ids + test_ids).items():
            val_test[v] = val_test.get(v, 0) + x / K_FOLDS
        del model
        torch.cuda.empty_cache()

    features.update({v: x.astype(np.float16) for v, x in val_test.items()})
    assert len(features) == len(train_ids) + len(val_ids) + len(test_ids)
    np.savez(OUTPUT_PATH, **features)
    print(f"Features saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
