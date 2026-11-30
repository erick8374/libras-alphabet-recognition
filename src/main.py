"""Ponto de entrada da aplicação de reconhecimento do alfabeto de Libras.

Uso:
    python src/main.py                      # abre a interface
    python src/main.py --source 0           # já abre a webcam 0
    python src/main.py --source foto.jpg    # já abre uma imagem
    python src/main.py --source video.mp4   # já abre um vídeo
    python src/main.py --source pasta/      # processa uma pasta inteira (lote)
    python src/main.py --cuda               # backend CUDA do cv2.dnn, se o OpenCV tiver
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gui import MODELS_DIR, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="índice da webcam, imagem, vídeo ou pasta para abrir ao iniciar")
    ap.add_argument("--cuda", action="store_true", help="usar o backend CUDA do cv2.dnn, se disponível")
    ap.add_argument("--models", type=Path, default=MODELS_DIR, help="pasta com os modelos .onnx + .json")
    args = ap.parse_args()
    run(args.source, args.cuda, args.models)


if __name__ == "__main__":
    main()
