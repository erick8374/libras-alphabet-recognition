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
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import DATA, MODELS, list_class_dirs, list_images
from classifier import square_roi

TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")
TASK_PATH = MODELS / "hand_landmarker.task"


class HandLandmarks:
    """Detecta uma mão e devolve 21 landmarks normalizados (x, y, z).

    ``video=True`` ativa o rastreamento entre quadros (webcam/vídeo): mais
    rápido e estável, mas os quadros precisam chegar em ordem.
    """

    def __init__(self, min_conf: float = 0.5, video: bool = False):
        self.video = video
        self._t0 = None
        import mediapipe as mp

        self._legacy = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._legacy = mp.solutions.hands.Hands(
                static_image_mode=not video, max_num_hands=1, min_detection_confidence=min_conf)
            return
        from mediapipe.tasks.python import BaseOptions, vision

        if not TASK_PATH.exists():
            print(f"Baixando o modelo do MediaPipe para {TASK_PATH} ...")
            TASK_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(TASK_URL, TASK_PATH)
        self._mp = mp
        self._tasks = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(TASK_PATH)),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_hands=1, min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf, min_tracking_confidence=min_conf))

    def __call__(self, bgr: np.ndarray):
        """Retorna (landmarks (21,3), 'Left'/'Right') ou (None, None)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self._legacy is not None:
            res = self._legacy.process(rgb)
            if not res.multi_hand_landmarks:
                return None, None
            lms = res.multi_hand_landmarks[0].landmark
            hand = res.multi_handedness[0].classification[0].label
        else:
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            if self.video:  # timestamps crescentes em ms, exigidos pelo modo VIDEO
                now = time.perf_counter()
                self._t0 = self._t0 if self._t0 is not None else now
                self._last_ts = max(int((now - self._t0) * 1000), getattr(self, "_last_ts", -1) + 1)
                res = self._tasks.detect_for_video(image, self._last_ts)
            else:
                res = self._tasks.detect(image)
            if not res.hand_landmarks:
                return None, None
            lms = res.hand_landmarks[0]
            hand = res.handedness[0][0].category_name
        return np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32), hand


def imread(path: Path):
    """cv2.imread que aceita caminhos com acentos no Windows."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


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
