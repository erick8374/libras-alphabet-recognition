"""Gera os dados de treino dos dois modelos a partir das imagens brutas.

Entrada (dataset coletado):
    data/raw/<LETRA>/*.jpg                  ou
    data/raw/<LETRA>/<pessoa>/*.jpg         (recomendado: permite separar por pessoa)

Para cada imagem, o MediaPipe detecta a mão e o script grava:
    data/landmarks.csv                      -> MLP   (21 landmarks + rótulo + split)
    data/crops/<split>/<LETRA>/<nome>.jpg   -> CNN   (recorte quadrado da mão)

A divisão treino/validação/teste é feita aqui, uma única vez, para que MLP e
CNN sejam avaliados exatamente nas mesmas imagens. Quando existem subpastas por
pessoa, a divisão é feita por pessoa (ninguém aparece em treino e teste ao
mesmo tempo), o que dá uma estimativa mais honesta para usuários novos.

Uso:
    python training/extract_landmarks.py
    python training/extract_landmarks.py --raw data/raw --val 0.15 --test 0.15
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from common import DATA, list_class_dirs, list_images
from classifier import square_roi
from detector import HandLandmarks, imread  # noqa: F401 (reexportado)


def _split_keys(keys, val: float, test: float, rng: random.Random) -> dict:
    keys = sorted(keys)
    rng.shuffle(keys)
    n = len(keys)
    n_test = max(1, round(n * test)) if test > 0 and n >= 3 else 0
    n_val = max(1, round(n * val)) if val > 0 and n - n_test >= 2 else 0
    return {k: "test" if i < n_test else "val" if i < n_test + n_val else "train"
            for i, k in enumerate(keys)}


def assign_splits(items: list[tuple[str, str]], val: float, test: float, seed: int,
                  by_group: bool = False) -> dict:
    """Mapeia cada (letra, chave) para train/val/test.

    - ``by_group``: a chave é a pessoa, sorteada uma única vez para todas as
      letras (quem cai no teste não aparece no treino em nenhuma letra);
    - caso contrário, a chave é a imagem, sorteada dentro de cada letra.
    """
    rng = random.Random(seed)
    if by_group:
        split = _split_keys({k for _, k in items}, val, test, rng)
        return {(label, k): split[k] for label, k in items}
    by_label = defaultdict(set)
    for label, key in items:
        by_label[label].add(key)
    split_of = {}
    for label in sorted(by_label):
        for k, s in _split_keys(by_label[label], val, test, rng).items():
            split_of[(label, k)] = s
    return split_of


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=DATA / "raw")
    ap.add_argument("--csv", type=Path, default=DATA / "landmarks.csv")
    ap.add_argument("--crops", type=Path, default=DATA / "crops")
    ap.add_argument("--crop-size", type=int, default=224, help="lado do recorte salvo (px)")
    ap.add_argument("--margin", type=float, default=0.25, help="margem do recorte em torno da mão")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Coleta das imagens e do grupo (pessoa) de cada uma
    samples = []  # (label, group, path)
    for cdir in list_class_dirs(args.raw):
        for p in list_images(cdir):
            rel = p.relative_to(cdir)
            group = rel.parts[0] if len(rel.parts) > 1 else ""
            samples.append((cdir.name.upper(), group, p))
    if not samples:
        raise SystemExit(f"Nenhuma imagem encontrada em {args.raw}")
    by_group = any(g for _, g, _ in samples)
    n_groups = len({g for _, g, _ in samples})
    if by_group and n_groups < 3:
        print(f"Aviso: só {n_groups} pessoa(s); dividindo por imagem.")
        by_group = False
    print(f"{len(samples)} imagens, divisão por {'pessoa' if by_group else 'imagem'}")

    keys = [(lbl, g if by_group else str(p)) for lbl, g, p in samples]
    split_of = assign_splits(keys, args.val, args.test, args.seed, by_group)

    detector = HandLandmarks()
    if args.crops.exists():  # saída gerada: recomeça do zero para não misturar divisões antigas
        shutil.rmtree(args.crops)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    cols = ["label", "split", "group", "handedness", "source"] + [f"{a}{i}" for i in range(21) for a in "xyz"]
    ok, missed = Counter(), Counter()
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, ((label, group, path), key) in enumerate(zip(samples, keys), 1):
            img = imread(path)
            lms, hand = detector(img) if img is not None else (None, None)
            if lms is None:
                missed[label] += 1
                continue
            split = split_of[key]
            roi = square_roi(img, lms, args.margin)
            if roi is None:
                missed[label] += 1
                continue
            out = args.crops / split / label / f"{group + '_' if group else ''}{path.stem}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            roi = cv2.resize(roi, (args.crop_size, args.crop_size), interpolation=cv2.INTER_AREA)
            cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(out))
            src = path.relative_to(args.raw).as_posix()
            w.writerow([label, split, group, hand, src] + [f"{v:.6f}" for v in lms.reshape(-1)])
            ok[label] += 1
            if i % 200 == 0:
                print(f"  {i}/{len(samples)}")

    print(f"\nMão detectada em {sum(ok.values())}/{len(samples)} imagens.")
    for label in sorted(set(ok) | set(missed)):
        print(f"  {label}: {ok[label]:5d} ok  {missed[label]:4d} sem mão")
    print(f"CSV: {args.csv}\nRecortes: {args.crops}")


if __name__ == "__main__":
    main()
