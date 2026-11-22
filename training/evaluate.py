"""Avalia os modelos já treinados em outro conjunto de dados (teste entre datasets).

Testar com pessoas, fundos e câmeras que o modelo nunca viu é a forma honesta
de medir a generalização. Prepare o conjunto com ``extract_landmarks.py``
(sem divisão: ``--val 0 --test 0``) e aponte o CSV e a pasta de recortes:

    python training/extract_landmarks.py --raw data/raw_outro --csv data/outro/landmarks.csv \\
        --crops data/outro/crops --val 0 --test 0
    python training/evaluate.py --csv data/outro/landmarks.csv --crops data/outro/crops --name outro

Só entram as letras que o modelo conhece. Todas as linhas/imagens são usadas,
qualquer que seja o ``split``. Relatórios em ``training/reports/<modelo>_<name>_*``.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from common import MODELS, ROOT, list_images, save_report
from classifier import CNNClassifier, LandmarkClassifier


def eval_mlp(model_path: Path, csv_path: Path, name: str, out: Path):
    clf = LandmarkClassifier(model_path)
    cols = [f"{a}{i}" for i in range(21) for a in "xyz"]
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] in clf.classes]
    if not rows:
        print("MLP: nenhuma letra em comum com o modelo.")
        return None
    lms = [np.array([float(r[c]) for c in cols], np.float32).reshape(21, 3) for r in rows]
    y_true = [clf.classes.index(r["label"]) for r in rows]
    y_pred = []
    for i in range(0, len(lms), 256):
        y_pred += [clf.classes.index(p.label) for p in clf.predict_batch(lms[i:i + 256])]
    return _report(clf.classes, y_true, y_pred, f"mlp_landmarks_{name}", out)


def eval_cnn(model_path: Path, crops: Path, name: str, out: Path):
    clf = CNNClassifier(model_path)
    y_true, y_pred = [], []
    for split_dir in sorted(p for p in crops.iterdir() if p.is_dir()):
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            if class_dir.name not in clf.classes:
                continue
            files = list_images(class_dir)
            for i in range(0, len(files), 64):
                imgs = [cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) for p in files[i:i + 64]]
                imgs = [im for im in imgs if im is not None]
                y_pred += [clf.classes.index(p.label) for p in clf.predict_batch(imgs)]
                y_true += [clf.classes.index(class_dir.name)] * len(imgs)
    if not y_true:
        print("CNN: nenhuma letra em comum com o modelo.")
        return None
    return _report(clf.classes, y_true, y_pred, f"cnn_mobilenet_{name}", out)


def _report(classes, y_true, y_pred, name, out):
    # Só as classes presentes no conjunto avaliado aparecem no relatório.
    present = sorted(set(y_true) | set(y_pred))
    remap = {c: i for i, c in enumerate(present)}
    return save_report(out, name, [classes[c] for c in present],
                       [remap[c] for c in y_true], [remap[c] for c in y_pred])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--crops", type=Path)
    ap.add_argument("--name", default="externo", help="sufixo dos relatórios")
    ap.add_argument("--mlp", type=Path, default=MODELS / "mlp_landmarks.onnx")
    ap.add_argument("--cnn", type=Path, default=MODELS / "cnn_mobilenet.onnx")
    ap.add_argument("--out", type=Path, default=ROOT / "training" / "reports")
    args = ap.parse_args()

    results = {}
    if args.mlp.exists():
        r = eval_mlp(args.mlp, args.csv, args.name, args.out)
        results["MLP"] = r and r["accuracy"]
    if args.crops and args.cnn.exists():
        r = eval_cnn(args.cnn, args.crops, args.name, args.out)
        results["CNN"] = r and r["accuracy"]
    print("\nResumo:", "  ".join(f"{k}: {v:.1%}" for k, v in results.items() if v is not None))


if __name__ == "__main__":
    main()
