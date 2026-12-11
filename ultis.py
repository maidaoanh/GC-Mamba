import random
import numpy as np
import torch
import torch.nn.functional as F
from collections import Counter
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score

from training.CustomizedDataset import to_device

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def calculate_metrics(y_pred, y_true):
    class_weights = {cls: 1.0 / count for cls, count in Counter(y_true).items()}
    sample_weights = [class_weights[cls] for cls in y_true]
    wa = accuracy_score(y_true, y_pred) * 100
    ua = balanced_accuracy_score(y_true, y_pred, sample_weight=sample_weights) * 100
    mf1 = f1_score(y_true, y_pred, average='macro') * 100
    wf1 = f1_score(y_true, y_pred, average='weighted') * 100
    return wa, ua, mf1, wf1


def print_model_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters: {total_params}")
    print(f"Trainable Parameters: {trainable_params}")


def run_epoch(model, dataloader, optimizer=None, aux_lambda=0.0, ema=None):
    train = optimizer is not None
    model.train(train)
    losses, preds, golds, probs = [], [], [], []

    with torch.set_grad_enabled(train):
        for batch in dataloader:
            batch = to_device(batch, device)
            out = model(batch)
            y = batch['labels']
            valid = y >= 0

            loss = F.cross_entropy(out['logits'][valid], y[valid])
            if aux_lambda > 0:
                for logits in out['aux_logits'].values():
                    loss = loss + aux_lambda * F.cross_entropy(logits[valid], y[valid])

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)

            losses.append(loss.item())
            preds.append(out['logits'][valid].argmax(-1).cpu())
            golds.append(y[valid].cpu())
            if not train:
                probs.append(out['logits'][valid].detach().softmax(-1).cpu())

    y_pred, y_true = torch.cat(preds).numpy(), torch.cat(golds).numpy()
    wa, ua, mf1, wf1 = calculate_metrics(y_pred, y_true)
    result = {'loss': float(np.mean(losses)), 'wa': wa, 'ua': ua, 'mf1': mf1, 'wf1': wf1}
    if not train:
        result['y_pred'] = y_pred.tolist()
        result['y_true'] = y_true.tolist()
        result['prob'] = torch.cat(probs).numpy().round(4).tolist()
    return result


def train_and_evaluate(model, train_loader, val_loader, test_loader, num_epochs, lr=2e-4,
                       weight_decay=1e-4, patience=15, aux_lambda=0.0, ema_decay=0.0, save_path=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Exponential moving average of the weights, updated after every optimizer step.
    # Validation, test and the saved checkpoint use the averaged weights.
    ema = None
    if ema_decay > 0:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True)
    eval_model = ema.module if ema is not None else model

    best, best_state, bad = None, None, 0
    for epoch in range(1, num_epochs + 1):
        train_res = run_epoch(model, train_loader, optimizer, aux_lambda, ema)
        val_res = run_epoch(eval_model, val_loader)
        test_res = run_epoch(eval_model, test_loader)
        scheduler.step()

        improved = best is None or val_res['wf1'] > best['valid']['wf1']
        if improved:
            best = {'epoch': epoch, 'valid': val_res, 'test': test_res}
            best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
            bad = 0
            if save_path:
                torch.save(best_state, save_path)
        else:
            bad += 1

        print(f"Epoch {epoch:3d} | Train Loss: {train_res['loss']:.4f} WF1: {train_res['wf1']:.2f} | "
              f"Val WF1: {val_res['wf1']:.2f} | Test WF1: {test_res['wf1']:.2f}" + (" *" if improved else ""))
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    print(f"\nBest Validation WF1: {best['valid']['wf1']:.2f} at epoch {best['epoch']} -> "
          f"Test WA: {best['test']['wa']:.2f}, UA: {best['test']['ua']:.2f}, WF1: {best['test']['wf1']:.2f}")
    return best


def model_prediction(model, dataloader):
    res = run_epoch(model, dataloader)
    print(f"\nTest Results - WA: {res['wa']:.2f}, UA: {res['ua']:.2f}, MF1: {res['mf1']:.2f}, WF1: {res['wf1']:.2f}")
    return res


def run_probes(model, dataloader, modalities):
    cases = [('full', (), ())]
    cases += [(f'no_{m}', (m,), ()) for m in modalities]
    cases += [(f'only_{m}', tuple(o for o in modalities if o != m), ()) for m in modalities]
    if model.g_params:
        cases += [('g_off_delta', (), ('delta',)), ('g_off_B', (), ('B',)), ('g_off_C', (), ('C',)),
                  ('g_off_BC', (), ('B', 'C')), ('g_off_all', (), ('delta', 'B', 'C'))]
    results = {}
    for name, mask_mods, g_off in cases:
        model.set_probe(mask_mods, g_off)
        results[name] = run_epoch(model, dataloader)['wf1']
        print(f"    [probe] {name:12s} test WF1 {results[name]:.2f}")
    model.set_probe((), ())
    return results


def soft_vote(prob_list, y_true):
    """Soft voting over seeds."""
    y_pred = np.mean([np.array(p) for p in prob_list], 0).argmax(-1)
    return calculate_metrics(y_pred, y_true)


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_confusion(y_true, y_pred, class_names, title, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True) * 100

    plt.figure(figsize=(8, 7))
    sns.set(font_scale=1.4)
    ax = sns.heatmap(
        cm_norm,
        annot=True, fmt=".1f", cmap="BuPu",
        xticklabels=class_names, yticklabels=class_names,
        annot_kws={"size": 14, "weight": "bold"},
        cbar_kws={"label": "Accuracy (%)"}
    )
    for i in range(len(class_names)):
        ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False, edgecolor='black', lw=2))

    ax.set_title(title, fontsize=18, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Label", fontsize=14, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=14, fontweight="bold")
    plt.xticks(rotation=35, ha="right", fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    plt.tight_layout()

    plt.savefig(save_path, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved to {save_path}")
