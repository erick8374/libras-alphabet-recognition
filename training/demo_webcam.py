"""Demonstração em tempo real dos modelos: webcam (ou vídeo/imagem) -> letra em Libras.

Serve para testar os modelos treinados. A interface final é a ``src/gui.py``;
as classes daqui (``LetterPipeline``, ``WordBuilder``) podem ser reaproveitadas nela.

Fluxo por quadro:
    quadro BGR -> MediaPipe (21 landmarks) -> MLP (landmarks)
                                           -> recorte da mão -> CNN (imagem)
               -> combinação das probabilidades -> voto nos últimos N quadros
               -> letra estável -> montagem da palavra

Uso:
    python training/demo_webcam.py                 # webcam 0
    python training/demo_webcam.py --source 1      # outra webcam
    python training/demo_webcam.py --source video.mp4
    python training/demo_webcam.py --source foto.jpg

Teclas: [m] troca o modelo (MLP / CNN / ambos)  [espaço] espaço
        [backspace] apaga  [c] limpa a palavra  [q] ou [Esc] sai
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from common import MODELS
from classifier import (CNNClassifier, LandmarkClassifier, Prediction, TemporalSmoother,
                        ensemble, square_roi)
from extract_landmarks import HandLandmarks, imread

# Ligações entre os 21 landmarks, para desenhar o esqueleto da mão.
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
MODES = ("ambos", "mlp", "cnn")


class LetterPipeline:
    """Quadro BGR -> (landmarks, previsão do quadro, letra estável)."""

    def __init__(self, mlp_path: Path, cnn_path: Path, use_cuda: bool = False,
                 window: int = 10, video: bool = True):
        self.detector = HandLandmarks(video=video)
        self.mlp = LandmarkClassifier(mlp_path) if mlp_path.exists() else None
        self.cnn = CNNClassifier(cnn_path, use_cuda=use_cuda) if cnn_path.exists() else None
        if not (self.mlp or self.cnn):
            raise SystemExit("Nenhum modelo em models/. Treine com train_mlp.py / train_cnn.py.")
        self.same_classes = bool(self.mlp and self.cnn and self.mlp.classes == self.cnn.classes)
        self.smoother = TemporalSmoother(window=window)
        self.mode = "ambos" if self.same_classes else ("mlp" if self.mlp else "cnn")

    def next_mode(self):
        options = [m for m in MODES if self._mode_ok(m)]
        self.mode = options[(options.index(self.mode) + 1) % len(options)]
        self.smoother.reset()

    def _mode_ok(self, mode):
        return {"ambos": self.same_classes, "mlp": self.mlp is not None, "cnn": self.cnn is not None}[mode]

    def classes(self):
        return (self.mlp or self.cnn).classes if self.mode != "cnn" else self.cnn.classes

    def process(self, frame: np.ndarray):
        landmarks, _ = self.detector(frame)
        if landmarks is None:
            self.smoother.update(None)
            return None, None, None, None, 0.0
        roi = square_roi(frame, landmarks)
        preds: list[Prediction] = []
        if self.mode in ("ambos", "mlp"):
            preds.append(self.mlp.predict(landmarks))
        if self.mode in ("ambos", "cnn") and roi is not None:
            preds.append(self.cnn.predict(roi))
        if not preds:
            return landmarks, roi, None, None, 0.0
        pred = preds[0] if len(preds) == 1 else ensemble(preds, self.mlp.classes)
        stable, stable_conf = self.smoother.update(pred.label, pred.confidence)
        return landmarks, roi, pred, stable, stable_conf


class WordBuilder:
    """Junta letras estáveis em texto.

    - uma letra entra quando fica estável por ``hold`` quadros seguidos;
    - para repetir a mesma letra (ex.: "SS"), basta mexer a mão ou tirá-la do quadro;
    - sem mão por ``space_after`` segundos, insere um espaço.
    """

    def __init__(self, hold: int = 12, space_after: float = 1.5):
        self.hold, self.space_after = hold, space_after
        self.text = ""
        self._candidate, self._count = None, 0
        self._no_hand_since = None

    def update(self, stable: str | None, hand_visible: bool) -> bool:
        """Retorna True quando uma letra acabou de ser adicionada."""
        now = time.perf_counter()
        if not hand_visible:
            self._no_hand_since = self._no_hand_since or now
            if self.text and not self.text.endswith(" ") and now - self._no_hand_since > self.space_after:
                self.text += " "
        else:
            self._no_hand_since = None
        if stable is None or stable != self._candidate:
            self._candidate, self._count = stable, (1 if stable else 0)
            return False
        self._count += 1
        if self._count == self.hold:
            self.text += stable
            return True
        return False

    def progress(self) -> float:
        return min(1.0, self._count / self.hold) if self._candidate else 0.0

    def backspace(self):
        self.text = self.text[:-1]

    def clear(self):
        self.text = ""


def draw(frame, landmarks, roi, pred, stable, stable_conf, words, pipe, fps):
    h, w = frame.shape[:2]
    if landmarks is not None:
        pts = (landmarks[:, :2] * [w, h]).astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2)
        for p in pts:
            cv2.circle(frame, tuple(p), 4, (0, 0, 255), -1)
    if roi is not None:  # miniatura do recorte que vai para a CNN
        thumb = cv2.resize(roi, (120, 120))
        frame[10:130, w - 130:w - 10] = thumb
        cv2.rectangle(frame, (w - 130, 10), (w - 10, 130), (255, 255, 255), 1)

    # Painel superior: modelo, FPS e top-3 do quadro atual
    cv2.rectangle(frame, (0, 0), (330, 120), (0, 0, 0), -1)
    cv2.putText(frame, f"modelo: {pipe.mode}   {fps:4.1f} FPS", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if pred is not None:
        clf = pipe.mlp if pipe.mode != "cnn" else pipe.cnn
        for i, (lbl, p) in enumerate(clf.top_k(pred.probs, 3)):
            y = 52 + i * 24
            cv2.putText(frame, lbl, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.rectangle(frame, (40, y - 14), (40 + int(200 * p), y - 2), (0, 200, 255), -1)
            cv2.putText(frame, f"{p:.0%}", (250, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    else:
        cv2.putText(frame, "mostre a mao para a camera", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

    # Barra inferior: palavra montada + progresso da letra atual
    cv2.rectangle(frame, (0, h - 60), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, words.text + "_", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.rectangle(frame, (0, h - 64), (int(w * words.progress()), h - 60), (0, 255, 255), -1)

    # Letra estável ao lado da mão (por último, para ficar por cima dos painéis)
    if landmarks is not None:
        pts = (landmarks[:, :2] * [w, h]).astype(int)
        x1, y0 = pts[:, 0].max(), pts[:, 1].min()
        org = (min(x1 + 15, w - 60), max(y0 + 50, 170))
        cv2.putText(frame, stable or "?", org, cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 8)
        cv2.putText(frame, stable or "?", org, cv2.FONT_HERSHEY_SIMPLEX, 1.8,
                    (0, 255, 255) if stable else (160, 160, 160), 3)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="índice da webcam, vídeo ou imagem")
    ap.add_argument("--mlp", type=Path, default=MODELS / "mlp_landmarks.onnx")
    ap.add_argument("--cnn", type=Path, default=MODELS / "cnn_mobilenet.onnx")
    ap.add_argument("--cuda", action="store_true", help="usar o backend CUDA do cv2.dnn, se houver")
    ap.add_argument("--no-flip", action="store_true", help="não espelhar a webcam")
    ap.add_argument("--save", type=Path, help="salvar o resultado (vídeo .mp4 ou imagem)")
    args = ap.parse_args()

    src = args.source
    is_image = Path(src).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    is_webcam = src.isdigit()
    pipe = LetterPipeline(args.mlp, args.cnn, args.cuda, video=not is_image)
    words = WordBuilder()

    if is_image:
        frame = imread(Path(src))
        if frame is None:
            raise SystemExit(f"Não foi possível abrir {src}")
        landmarks, roi, pred, _, _ = pipe.process(frame)
        label = pred.label if pred else None  # imagem única: sem voto temporal
        out = draw(frame.copy(), landmarks, roi, pred, label, 0, words, pipe, 0)
        print(f"Letra: {label}  confiança: {pred.confidence:.2f}" if pred else "Nenhuma mão detectada.")
        if args.save:
            cv2.imwrite(str(args.save), out)
        cv2.imshow("Libras", out)
        cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(int(src) if is_webcam else src)
    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit(f"Não foi possível abrir a fonte {src}")
    writer, fps, t_last = None, 0.0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if is_webcam and not args.no_flip:
            frame = cv2.flip(frame, 1)  # visão de espelho, mais natural para o usuário
        landmarks, roi, pred, stable, stable_conf = pipe.process(frame)
        words.update(stable, landmarks is not None)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
        t_last = now
        out = draw(frame, landmarks, roi, pred, stable, stable_conf, words, pipe, fps)
        if args.save:
            writer = writer or cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                               (out.shape[1], out.shape[0]))
            writer.write(out)
        cv2.imshow("Libras", out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            pipe.next_mode()
        elif key == ord("c"):
            words.clear()
        elif key == 8:
            words.backspace()
        elif key == 32:
            words.text += " "
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Texto final: {words.text.strip()}")


if __name__ == "__main__":
    main()
