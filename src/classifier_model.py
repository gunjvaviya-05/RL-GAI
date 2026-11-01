"""
Downstream arrhythmia classifiers + training / fine-tuning / metric helpers.

  cnn          small residual 1D CNN (style of Kachuee et al., 2018), ~55k parameters.
               Used INSIDE the RL loop because it is fine-tuned thousands of times.
  transformer  lightweight Transformer encoder using the hyper-parameters of Ikram et al. (2025)
               (embedding 64, 4 heads, dropout 0.1). Used to test whether the curriculum learned
               with the CNN transfers to a different architecture.
"""
import sys, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score

import config as C
from utils import set_seed


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.b2 = nn.BatchNorm1d(ch)
        self.pool = nn.MaxPool1d(5, stride=2, padding=2)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return self.pool(F.relu(h + x))


class ECGCNN(nn.Module):
    def __init__(self, n_classes=C.NUM_CLASSES, ch=32, n_blocks=5, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(ch) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.Linear(ch, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, n_classes))

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.blocks(self.stem(x))
        return self.head(h.mean(-1))


class ECGTransformer(nn.Module):
    """Beats are cut into short patches (conv patch embedding), given learned positional
    embeddings, passed through a Transformer encoder, averaged over time and classified.
    Ikram et al. flatten the beat into one 64-d vector before attention; we keep a proper
    token sequence so self-attention actually operates across time."""

    def __init__(self, n_classes=C.NUM_CLASSES):
        super().__init__()
        t = C.TRANSFORMER
        d = t["d_model"]
        self.embed = nn.Conv1d(1, d, kernel_size=t["patch"], stride=t["patch"])
        n_tokens = C.SIGNAL_LEN // t["patch"]
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, t["heads"], t["ff_dim"], t["dropout"], batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, t["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(t["dropout"]), nn.Linear(d, n_classes))

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.embed(x).transpose(1, 2)            # (B, tokens, d)
        h = self.encoder(h + self.pos[:, :h.shape[1]])
        return self.head(self.norm(h).mean(1))


def build_classifier(arch="cnn"):
    if arch == "cnn":
        return ECGCNN()
    if arch == "transformer":
        return ECGTransformer()
    raise ValueError(arch)


# ------------------------------------------------------------------ training helpers
def _loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


@torch.no_grad()
def predict(model, X, device, batch_size=256):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=list(range(C.NUM_CLASSES)), average="macro", zero_division=0)


def per_class_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=list(range(C.NUM_CLASSES)), average=None, zero_division=0)


def train_one_pass(model, opt, X, y, device, batch_size, criterion=None):
    """One shuffled pass over (X, y). Used both for full training and for RL fine-tuning rounds."""
    criterion = criterion or nn.CrossEntropyLoss()
    model.train()
    total = 0.0
    for xb, yb in _loader(X, y, batch_size, shuffle=True):
        xb, yb = xb.to(device), yb.to(device)
        loss = criterion(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    return total / max(len(X), 1)


def train_classifier(X_tr, y_tr, X_val, y_val, device, seed=0, class_weights=None,
                     epochs=None, verbose=True, arch="cnn"):
    """Train from scratch; keep the checkpoint with the best validation macro-F1 (early stopping)."""
    cfg = C.CLF
    epochs = epochs or cfg["epochs"]
    set_seed(seed)
    model = build_classifier(arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    w = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    best, best_state, bad, history = -1.0, None, 0, []
    for ep in range(epochs):
        loss = train_one_pass(model, opt, X_tr, y_tr, device, cfg["batch_size"], crit)
        f1 = macro_f1(y_val, predict(model, X_val, device))
        history.append({"epoch": ep + 1, "train_loss": loss, "val_macro_f1": f1})
        if verbose:
            print(f"    epoch {ep + 1:2d}  loss {loss:.4f}  val macro-F1 {f1:.4f}")
        if f1 > best:
            best, best_state, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                if verbose:
                    print("    early stopping")
                break
    model.load_state_dict(best_state)
    return model, history


def compute_metrics(y_true, y_pred):
    labels = list(range(C.NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm_pct = 100.0 * cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f.mean()),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "per_class": {C.CLASS_NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                         "f1": float(f[i]), "support": int(s[i])} for i in labels},
        "confusion": cm.tolist(),
        "confusion_pct": cm_pct.tolist(),
    }
