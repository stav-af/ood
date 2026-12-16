import torch
from sklearn.metrics import roc_auc_score


def metrics(y, pred, new_score, n_train, n_hold, order):
    NEW, BAD = n_train, n_train + 1
    t = y.clone()
    t[(y >= n_train) & (y < n_train + n_hold)] = NEW
    t[y >= n_train + n_hold] = BAD

    known, new, bad = t < n_train, t == NEW, t == BAD
    s = new_score.numpy()

    r = {
        "known_acc":        (pred[known] == t[known]).float().mean().item(),
        "new_recall":       (pred[new] == NEW).float().mean().item(),
        "bad_reject":       (pred[bad] == BAD).float().mean().item(),    # labelled exactly bad
        "bad_rejected_any": (pred[bad] >= NEW).float().mean().item(),    # labelled new or bad
        "auroc_known_vs_new": roc_auc_score(new[known | new].numpy(), s[(known | new).numpy()]),
        "auroc_known_vs_bad": roc_auc_score(bad[known | bad].numpy(), s[(known | bad).numpy()]),
        "combined_acc":     (pred == t).float().mean().item(),
    }
    r["balanced_acc"] = (r["known_acc"] + r["new_recall"] + r["bad_reject"]) / 3

    for b in range(n_train + n_hold, len(order)):       # per bad class
        r[f"reject_{order[b]}"] = (pred[y == b] >= NEW).float().mean().item()
    return r