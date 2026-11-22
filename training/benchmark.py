"""Mede o tempo de inferência e o FPS dos modelos ONNX no cv2.dnn (CPU e, se houver, CUDA).

Mede só a classificação (sem MediaPipe nem interface), para a tabela de
resultados do README.

Uso:
    python training/benchmark.py
    python training/benchmark.py --runs 500
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from common import MODELS
from classifier import CNNClassifier, LandmarkClassifier, cuda_available


def bench(fn, runs: int, warmup: int = 20) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    return (time.perf_counter() - t0) / runs * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=300)
    args = ap.parse_args()

    print(f"OpenCV {cv2.__version__} | CUDA no OpenCV: {'sim' if cuda_available() else 'não'}")
    backends = [False] + ([True] if cuda_available() else [])
    rng = np.random.default_rng(0)
    landmarks = rng.random((21, 3), dtype=np.float32)
    roi = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)

    print(f"\n{'Modelo':<22}{'Backend':<9}{'ms/quadro':>10}{'FPS':>9}")
    for name, cls, x in (("mlp_landmarks", LandmarkClassifier, landmarks),
                         ("cnn_mobilenet", CNNClassifier, roi)):
        path = MODELS / f"{name}.onnx"
        if not path.exists():
            print(f"{name:<22}(não encontrado: treine primeiro)")
            continue
        for use_cuda in backends:
            clf = cls(path, use_cuda=use_cuda)
            ms = bench(lambda: clf.predict(x), args.runs)
            print(f"{name:<22}{clf.device:<9}{ms:>10.2f}{1000 / ms:>9.0f}")


if __name__ == "__main__":
    main()
