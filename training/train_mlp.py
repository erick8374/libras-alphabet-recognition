"""Treina o MLP sobre os landmarks da mão e exporta para ONNX.

Entrada: CSV gerado por ``extract_landmarks.py`` (colunas ``label``, ``split``
e ``x0, y0, z0, ..., x20, y20, z20``).
Saída:  ``models/mlp_landmarks.onnx`` + ``.json`` e relatórios em ``training/reports``.

A avaliação final é feita com ``cv2.dnn`` (o mesmo caminho usado pela aplicação).

Uso:
    python training/train_mlp.py
    python training/train_mlp.py --csv data/landmarks.csv --epochs 300
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np

from common import DATA, MODELS, ROOT, get_device, save_metadata, save_report, seed_everything
from classifier import LandmarkClassifier, normalize_landmarks

import torch
from torch import nn

FEATURES = 63


class LandmarkMLP(nn.Module):
    def __init__(self, num_classes: int, hidden=(256, 128), dropout: float = 0.3):
        super().__init__()
        layers, d = [], FEATURES
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def load_csv(path: Path):
    import csv

    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"CSV vazio: {path}")
    cols = [f"{a}{i}" for i in range(21) for a in "xyz"]
    feats = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float32)
    X = np.stack([normalize_landmarks(v.reshape(21, 3)) for v in feats])
    labels = np.array([r["label"] for r in rows])
    splits = np.array([r.get("split", "") or "train" for r in rows])
    return X, labels, splits


def augment(x: torch.Tensor, mirror: bool) -> torch.Tensor:
    """Aumento de dados sobre os landmarks normalizados (B, 63)."""
    b = x.shape[0]
    pts = x.view(b, 21, 3).clone()
    if mirror:  # mão esquerda <-> direita
        flip = torch.rand(b, device=x.device) < 0.5
        pts[flip, :, 0] *= -1
    ang = (torch.rand(b, device=x.device) - 0.5) * math.radians(30)  # ±15°
    c, s = torch.cos(ang), torch.sin(ang)
    xr = c[:, None] * pts[..., 0] - s[:, None] * pts[..., 1]
    yr = s[:, None] * pts[..., 0] + c[:, None] * pts[..., 1]
    pts[..., 0], pts[..., 1] = xr, yr
    pts *= 1 + (torch.rand(b, 1, 3, device=x.device) - 0.5) * 0.2  # escala ±10% por eixo
    pts += torch.randn_like(pts) * 0.02
    return pts.view(b, -1)


def run_epoch(model, X, y, opt, device, batch, train, mirror):
    model.train(train)
    idx = torch.randperm(len(X)) if train else torch.arange(len(X))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05 if train else 0.0)
    total, correct, loss_sum = 0, 0, 0.0
    for i in range(0, len(X), batch):
        j = idx[i:i + batch]
        xb, yb = X[j].to(device), y[j].to(device)
        if train:
            xb = augment(xb, mirror)
        with torch.set_grad_enabled(train):
            out = model(xb)
            loss = loss_fn(out, yb)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
        loss_sum += loss.item() * len(j)
        correct += (out.argmax(1) == yb).sum().item()
        total += len(j)
    return loss_sum / total, correct / total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=DATA / "landmarks.csv")
    ap.add_argument("--out", type=Path, default=MODELS / "mlp_landmarks.onnx")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=30, help="épocas sem melhora antes de parar")
    ap.add_argument("--no-mirror", action="store_true", help="não espelhar a mão no aumento de dados")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    X, labels, splits = load_csv(args.csv)
    classes = sorted(set(labels))
    cid = {c: i for i, c in enumerate(classes)}
    y = np.array([cid[l] for l in labels], dtype=np.int64)

    tr, va, te = (splits == "train"), (splits == "val"), (splits == "test")
    if not va.any():
        raise SystemExit("O CSV não tem amostras de validação (split == 'val').")
    print(f"Classes ({len(classes)}): {' '.join(classes)}")
    print(f"Amostras: treino={tr.sum()} validação={va.sum()} teste={te.sum()}")

    device = get_device()
    Xt = {k: torch.from_numpy(X[m]) for k, m in (("train", tr), ("val", va))}
    yt = {k: torch.from_numpy(y[m]) for k, m in (("train", tr), ("val", va))}

    model = LandmarkMLP(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best, best_state, wait = -1.0, None, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, Xt["train"], yt["train"], opt, device, args.batch, True, not args.no_mirror)
        vl, vacc = run_epoch(model, Xt["val"], yt["val"], None, device, 1024, False, False)
        sched.step()
        for k, v in zip(hist, (tl, vl, ta, vacc)):
            hist[k].append(v)
        if vacc > best:
            best, best_state, wait = vacc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if ep % 10 == 0 or ep == 1:
            print(f"época {ep:3d}  loss {tl:.3f}/{vl:.3f}  acc {ta:.3f}/{vacc:.3f}")
        if wait >= args.patience:
            print(f"Parada antecipada na época {ep}.")
            break
    print(f"Melhor acurácia de validação: {best:.4f} ({time.time() - t0:.0f}s)")

    # Exportação para ONNX
    model.load_state_dict(best_state)
    model.cpu().eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, torch.zeros(1, FEATURES), str(args.out),
        input_names=["landmarks"], output_names=["logits"],
        dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13, dynamo=False,
    )
    save_metadata(args.out, {
        "model": "mlp_landmarks",
        "classes": classes,
        "input": "21 landmarks MediaPipe -> normalize_landmarks() -> 63 floats",
        "val_accuracy": best,
    })
    print(f"Modelo salvo em {args.out}")

    # Avaliação com cv2.dnn (caminho da aplicação)
    eval_mask = te if te.any() else va
    clf = LandmarkClassifier(args.out)
    feats = X[eval_mask]
    logits = np.concatenate([clf._forward(feats[i:i + 256]) for i in range(0, len(feats), 256)])
    y_pred = logits.argmax(1)
    with torch.no_grad():  # confere que ONNX/cv2.dnn reproduz o PyTorch
        ref = model(torch.from_numpy(feats)).numpy()
    print(f"Diferença máxima PyTorch x cv2.dnn: {np.abs(ref - logits).max():.2e}")
    save_report(ROOT / "training" / "reports", "mlp_landmarks", classes, y[eval_mask], y_pred, hist)


if __name__ == "__main__":
    main()
