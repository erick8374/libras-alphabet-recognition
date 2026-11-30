"""Detecção da mão e dos 21 landmarks com o MediaPipe Hands.

Usado pela aplicação (``gui.py``) e pelos scripts de treino (``training/``),
para que treino e inferência vejam exatamente os mesmos pontos.

Com o MediaPipe antigo (``mp.solutions.hands``) nada precisa ser baixado. Nas
versões novas (somente API ``tasks``), o modelo ``hand_landmarker.task`` é
baixado uma única vez para ``models/`` — rode a aplicação uma vez com internet
antes da apresentação.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"

# Ligações entre os 21 landmarks, para desenhar o esqueleto da mão.
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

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
            # Bytes em vez do caminho: evita falhas com acentos no caminho (Windows).
            base_options=BaseOptions(model_asset_buffer=TASK_PATH.read_bytes()),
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



def imwrite(path: Path, image: np.ndarray) -> bool:
    """cv2.imwrite que aceita caminhos com acentos no Windows."""
    ok, buf = cv2.imencode(Path(path).suffix or ".png", image)
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def draw_hand(image: np.ndarray, landmarks, color=(0, 255, 0), thickness: int = 2) -> np.ndarray:
    """Desenha o esqueleto da mão (landmarks normalizados 0..1) sobre ``image``."""
    h, w = image.shape[:2]
    pts = (np.asarray(landmarks)[:, :2] * [w, h]).astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(image, tuple(pts[a]), tuple(pts[b]), color, thickness, cv2.LINE_AA)
    for p in pts:
        cv2.circle(image, tuple(p), thickness + 2, (0, 0, 255), -1, cv2.LINE_AA)
    return image
