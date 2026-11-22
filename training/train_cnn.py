"""Treina a CNN (MobileNetV2, transfer learning) sobre os recortes da mão e exporta para ONNX.

Entrada: ``data/crops/{train,val,test}/<LETRA>/*.jpg`` (gerado por ``extract_landmarks.py``).
Saída:  ``models/cnn_mobilenet.onnx`` + ``.json`` e relatórios em ``training/reports``.

Treino em duas fases: primeiro só a cabeça de classificação (backbone congelado),
depois a rede inteira com taxa de aprendizado menor. A avaliação final é feita
com ``cv2.dnn`` lendo as imagens com ``cv2.imread``, igual à aplicação.

Uso:
    python training/train_cnn.py                      # usa GPU (CUDA) se o PyTorch tiver
    python training/train_cnn.py --size 160 --epochs 25
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import cv2
import numpy as np

from common import DATA, MODELS, ROOT, get_device, list_images, save_metadata, save_report, seed_everything
from classifier import CNNClassifier

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.last_channel, num_classes))
    return model


def make_loaders(root: Path, size: int, batch: int, workers: int, mirror: bool):
    aug = [
        transforms.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.4, 0.4, 0.3, 0.05),
        transforms.RandomGrayscale(0.1),
    ]
    if mirror:
        aug.append(transforms.RandomHorizontalFlip())
    train_tf = transforms.Compose(aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    train_ds = datasets.ImageFolder(root / "train", train_tf)
    val_ds = datasets.ImageFolder(root / "val", eval_tf)
    if val_ds.classes != train_ds.classes:
        raise SystemExit("As pastas train/ e val/ precisam ter as mesmas classes.")
    kw = dict(num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
    return (
        DataLoader(train_ds, batch, shuffle=True, drop_last=len(train_ds) > batch, **kw),
        DataLoader(val_ds, batch * 2, shuffle=False, **kw),
        train_ds.classes,
    )


def run_epoch(model, loader, opt, device, train, scaler):
    model.train(train)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1 if train else 0.0)
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=scaler is not None):
            out = model(xb)
            loss = loss_fn(out, yb)
        if train:
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        loss_sum += loss.item() * len(yb)
        correct += (out.argmax(1) == yb).sum().item()
        total += len(yb)
    return loss_sum / total, correct / total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA / "crops")
    ap.add_argument("--out", type=Path, default=MODELS / "cnn_mobilenet.onnx")
    ap.add_argument("--size", type=int, default=128, help="lado da imagem de entrada")
    ap.add_argument("--epochs", type=int, default=20, help="total de épocas (as 3 primeiras só na cabeça)")
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32, help="32 cabe numa GTX 1050 de 4 GB")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="não baixar pesos do ImageNet")
    ap.add_argument("--cpu", action="store_true", help="forçar CPU mesmo com GPU disponível")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device(prefer_cuda=not args.cpu)
    print(f"Dispositivo de treino: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    train_dl, val_dl, classes = make_loaders(args.data, args.size, args.batch, args.workers, not args.no_mirror)
    print(f"Classes ({len(classes)}): {' '.join(classes)}")
    print(f"Imagens: treino={len(train_dl.dataset)} validação={len(val_dl.dataset)}")

    model = build_model(len(classes), pretrained=not args.no_pretrained).to(device)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best, best_state, wait = -1.0, None, 0
    t0 = time.time()

    def set_phase(finetune: bool):
        for p in model.features.parameters():
            p.requires_grad = finetune
        params = [p for p in model.parameters() if p.requires_grad]
        lr = args.lr * (0.1 if finetune else 1.0)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        n = max(1, args.epochs - args.head_epochs) if finetune else max(1, args.head_epochs)
        return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n)

    opt, sched = set_phase(finetune=args.head_epochs == 0)
    for ep in range(1, args.epochs + 1):
        if ep == args.head_epochs + 1 and args.head_epochs > 0:
            print("-> ajuste fino da rede inteira")
            opt, sched = set_phase(finetune=True)
            wait = 0
        tl, ta = run_epoch(model, train_dl, opt, device, True, scaler)
        vl, vacc = run_epoch(model, val_dl, None, device, False, None)
        sched.step()
        for k, v in zip(hist, (tl, vl, ta, vacc)):
            hist[k].append(v)
        mark = ""
        if vacc > best:
            best, best_state, wait, mark = vacc, copy.deepcopy(model.state_dict()), 0, " *"
        elif ep > args.head_epochs:
            wait += 1
        print(f"época {ep:2d}  loss {tl:.3f}/{vl:.3f}  acc {ta:.3f}/{vacc:.3f}  "
              f"{time.time() - t0:.0f}s{mark}")
        if wait >= args.patience:
            print(f"Parada antecipada na época {ep}.")
            break
    print(f"Melhor acurácia de validação: {best:.4f}")

    # Exportação para ONNX
    model.load_state_dict(best_state)
    model.cpu().eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, torch.zeros(1, 3, args.size, args.size), str(args.out),
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13, dynamo=False, do_constant_folding=True,
    )
    save_metadata(args.out, {
        "model": "cnn_mobilenet_v2",
        "classes": classes,
        "input_size": args.size,
        "mean": MEAN,
        "std": STD,
        "input": "recorte quadrado da mão (square_roi), RGB, NCHW, normalizado",
        "val_accuracy": best,
    })
    size_mb = args.out.stat().st_size / 1e6
    print(f"Modelo salvo em {args.out} ({size_mb:.1f} MB)")

    # Avaliação com cv2.dnn (caminho da aplicação)
    split = "test" if (args.data / "test").exists() else "val"
    clf = CNNClassifier(args.out)
    y_true, y_pred = [], []
    for ci, c in enumerate(classes):
        folder = args.data / split / c
        for p in list_images(folder) if folder.exists() else []:
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            y_true.append(ci)
            y_pred.append(classes.index(clf.predict(img).label))
    print(f"Avaliação em '{split}' com cv2.dnn ({len(y_true)} imagens)")
    save_report(ROOT / "training" / "reports", "cnn_mobilenet", classes, y_true, y_pred, hist)


if __name__ == "__main__":
    main()
