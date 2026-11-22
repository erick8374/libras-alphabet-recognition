"""Utilitários compartilhados pelos scripts de treino."""
from __future__ import annotations

import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODELS = ROOT / "models"
DATA = ROOT / "data"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Acentos corretos no console do Windows
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

# O exportador ONNX "legado" (dynamo=False) é usado de propósito: gera grafos que o cv2.dnn lê bem.
warnings.filterwarnings("ignore", message=".*legacy TorchScript-based ONNX export.*")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def list_class_dirs(root: Path) -> list[Path]:
    """Subpastas de ``root`` (uma por letra), em ordem alfabética."""
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not dirs:
        raise SystemExit(f"Nenhuma pasta de classe encontrada em {root}")
    return dirs


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def get_device(prefer_cuda: bool = True):
    import torch

    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_metadata(onnx_path: Path, meta: dict) -> Path:
    path = onnx_path.with_suffix(".json")
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_report(out_dir: Path, name: str, classes: list[str], y_true, y_pred, history=None) -> dict:
    """Salva acurácia, relatório por classe e matriz de confusão (PNG + JSON)."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(classes)))
    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    result = {"model": name, "accuracy": acc, "report": report, "confusion_matrix": cm.tolist()}
    if history:
        result["history"] = history
    (out_dir / f"{name}_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _plot_confusion(cm, classes, f"{name} — acurácia {acc:.1%}", out_dir / f"{name}_confusion.png")
    if history:
        _plot_history(history, name, out_dir / f"{name}_history.png")

    print(classification_report(y_true, y_pred, labels=labels, target_names=classes, zero_division=0))
    print(f"Acurácia ({name}): {acc:.4f}")
    return result


def _plot_confusion(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.45), max(5, n * 0.4)))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes)
    ax.set_yticks(range(n), classes)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_history(history: dict, name: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(history["train_loss"], label="treino")
    a1.plot(history["val_loss"], label="validação")
    a1.set_title("Loss")
    a1.set_xlabel("época")
    a1.legend()
    a2.plot(history["train_acc"], label="treino")
    a2.plot(history["val_acc"], label="validação")
    a2.set_title("Acurácia")
    a2.set_xlabel("época")
    a2.legend()
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
