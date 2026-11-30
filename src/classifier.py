"""Inferência dos modelos de reconhecimento de letras em Libras.

Os dois modelos são treinados em PyTorch (pasta ``training/``), exportados
para ONNX e executados aqui pelo módulo ``cv2.dnn`` do OpenCV, com suporte
opcional ao backend CUDA.

* ``LandmarkClassifier``: MLP sobre os 21 landmarks da mão (MediaPipe).
* ``CNNClassifier``: CNN (MobileNetV2) sobre o recorte da mão (ROI).
* ``TemporalSmoother``: voto nos últimos N quadros para estabilizar a letra.

Cada modelo ``X.onnx`` vem acompanhado de ``X.json`` com as classes e os
parâmetros de entrada. As funções ``normalize_landmarks`` e ``square_roi``
são usadas tanto no treino quanto aqui, garantindo a mesma entrada.

Exemplo de uso::

    from classifier import LandmarkClassifier, CNNClassifier, square_roi

    mlp = LandmarkClassifier("models/mlp_landmarks.onnx")
    letra, conf, probs = mlp.predict(landmarks)        # landmarks: (21, 3)

    cnn = CNNClassifier("models/cnn_mobilenet.onnx", use_cuda=True)
    roi = square_roi(frame_bgr, landmarks)             # recorte da mão
    letra, conf, probs = cnn.predict(roi)
"""
from __future__ import annotations

import json
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

NUM_LANDMARKS = 21

# Pares de landmarks usados para medir a escala da mão (punho -> base dos dedos).
_SCALE_PAIRS = ((0, 5), (0, 9), (0, 13), (0, 17))


# --------------------------------------------------------------------------- #
# Pré-processamento compartilhado entre treino e inferência
# --------------------------------------------------------------------------- #
def normalize_landmarks(landmarks) -> np.ndarray:
    """Converte 21 landmarks (x, y, z) em um vetor de 63 características.

    - translada para o punho (landmark 0) ficar na origem;
    - divide pela escala média da palma, deixando o vetor invariante
      à distância da mão em relação à câmera.

    Aceita os landmarks normalizados do MediaPipe (x, y em [0, 1]) ou em
    pixels; o resultado é o mesmo, pois a escala é removida.
    """
    pts = np.asarray(landmarks, dtype=np.float32).reshape(NUM_LANDMARKS, -1)
    if pts.shape[1] == 2:
        pts = np.hstack([pts, np.zeros((NUM_LANDMARKS, 1), np.float32)])
    pts = pts[:, :3] - pts[0, :3]
    scale = np.mean([np.linalg.norm(pts[b, :2] - pts[a, :2]) for a, b in _SCALE_PAIRS])
    if scale < 1e-6:
        scale = 1.0
    return (pts / scale).reshape(-1).astype(np.float32)


def landmarks_to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    """Converte landmarks normalizados do MediaPipe (0..1) em pixels (21, 2)."""
    pts = np.asarray(landmarks, dtype=np.float32).reshape(NUM_LANDMARKS, -1)[:, :2]
    return pts * np.array([width, height], dtype=np.float32)


def square_roi_box(shape, landmarks, margin: float = 0.25) -> tuple[int, int, int] | None:
    """Caixa quadrada (left, top, lado) em pixels usada por ``square_roi``.

    Pode sair dos limites da imagem; ``square_roi`` completa com a borda.
    """
    h, w = shape[:2]
    pts = np.asarray(landmarks, dtype=np.float32).reshape(NUM_LANDMARKS, -1)[:, :2]
    if pts.max() <= 1.5:  # coordenadas normalizadas
        pts = pts * np.array([w, h], dtype=np.float32)

    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * margin)
    if side < 8:
        return None
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    return left, top, int(round(side))


def square_roi(image: np.ndarray, landmarks, margin: float = 0.25) -> np.ndarray | None:
    """Recorta um quadrado em torno da mão, com margem, a partir dos landmarks.

    ``landmarks`` pode estar normalizado (0..1, padrão MediaPipe) ou em pixels.
    Regiões fora da imagem são preenchidas por replicação da borda, para que
    o recorte continue quadrado e centrado na mão. Retorna ``None`` se a caixa
    for degenerada.
    """
    h, w = image.shape[:2]
    box = square_roi_box(image.shape, landmarks, margin)
    if box is None:
        return None
    left, top, side = box

    pad_l, pad_t = max(0, -left), max(0, -top)
    pad_r, pad_b = max(0, left + side - w), max(0, top + side - h)
    if any((pad_l, pad_t, pad_r, pad_b)):
        image = cv2.copyMakeBorder(image, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        left += pad_l
        top += pad_t
    return image[top:top + side, left:left + side].copy()


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------------------- #
# Carregamento de modelos ONNX com cv2.dnn
# --------------------------------------------------------------------------- #
def cuda_available() -> bool:
    """True se o OpenCV foi compilado com CUDA e há GPU disponível."""
    try:
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except (cv2.error, AttributeError):
        return False


def _load_net(onnx_path: Path, use_cuda: bool) -> tuple[cv2.dnn.Net, str]:
    # Lido pelos bytes: o OpenCV no Windows não abre caminhos com acentos (ex.: "Área de Trabalho").
    net = cv2.dnn.readNetFromONNX(np.fromfile(str(onnx_path), dtype=np.uint8))
    if use_cuda and cuda_available():
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        return net, "CUDA"
    # Backend padrão do OpenCV na CPU (no OpenCV 5 não é preciso definir o target).
    return net, "CPU"


@dataclass
class Prediction:
    label: str
    confidence: float
    probs: np.ndarray

    def __iter__(self):  # permite: letra, conf, probs = modelo.predict(...)
        return iter((self.label, self.confidence, self.probs))


class _OnnxClassifier:
    def __init__(self, onnx_path: str | Path, use_cuda: bool = False):
        self.onnx_path = Path(onnx_path)
        meta_path = self.onnx_path.with_suffix(".json")
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Modelo não encontrado: {self.onnx_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadados não encontrados: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = self.meta["classes"]
        self.net, self.device = _load_net(self.onnx_path, use_cuda)
        self.last_inference_ms = 0.0

    def _forward(self, blob: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        self.net.setInput(blob)
        out = self.net.forward()
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return out.reshape(out.shape[0], -1)

    def _to_predictions(self, logits: np.ndarray) -> list[Prediction]:
        probs = softmax(logits.astype(np.float32))
        preds = []
        for p in probs:
            i = int(np.argmax(p))
            preds.append(Prediction(self.classes[i], float(p[i]), p))
        return preds

    def top_k(self, probs: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        idx = np.argsort(probs)[::-1][:k]
        return [(self.classes[i], float(probs[i])) for i in idx]


class LandmarkClassifier(_OnnxClassifier):
    """MLP sobre os 21 landmarks (63 valores normalizados)."""

    def predict(self, landmarks) -> Prediction:
        return self.predict_batch([landmarks])[0]

    def predict_batch(self, landmarks_list) -> list[Prediction]:
        x = np.stack([normalize_landmarks(lm) for lm in landmarks_list]).astype(np.float32)
        return self._to_predictions(self._forward(x))


class CNNClassifier(_OnnxClassifier):
    """CNN sobre o recorte da mão (imagem BGR do OpenCV)."""

    def __init__(self, onnx_path: str | Path, use_cuda: bool = False):
        super().__init__(onnx_path, use_cuda)
        self.input_size = int(self.meta["input_size"])
        self.mean = np.array(self.meta["mean"], dtype=np.float32)
        self.std = np.array(self.meta["std"], dtype=np.float32)

    def make_blob(self, rois_bgr) -> np.ndarray:
        """Redimensiona, converte BGR->RGB e normaliza (média/desvio do ImageNet)."""
        s = self.input_size
        batch = []
        for roi in rois_bgr:
            img = cv2.resize(roi, (s, s), interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch.append(((img - self.mean) / self.std).transpose(2, 0, 1))
        return np.ascontiguousarray(np.stack(batch), dtype=np.float32)

    def predict(self, roi_bgr: np.ndarray) -> Prediction:
        return self.predict_batch([roi_bgr])[0]

    def predict_batch(self, rois_bgr) -> list[Prediction]:
        return self._to_predictions(self._forward(self.make_blob(rois_bgr)))


# --------------------------------------------------------------------------- #
# Pós-processamento
# --------------------------------------------------------------------------- #
class TemporalSmoother:
    """Estabiliza a letra prevista por voto nos últimos ``window`` quadros.

    Só devolve uma letra quando ela aparece em pelo menos ``min_ratio`` da
    janela, com confiança média acima de ``min_conf``. Caso contrário,
    devolve ``None`` (mão em transição entre letras).
    """

    def __init__(self, window: int = 10, min_ratio: float = 0.6, min_conf: float = 0.5):
        self.window = window
        self.min_ratio = min_ratio
        self.min_conf = min_conf
        self.history: deque[tuple[str, float]] = deque(maxlen=window)

    def update(self, label: str | None, confidence: float = 0.0) -> tuple[str | None, float]:
        if label is None:
            self.history.clear()
            return None, 0.0
        self.history.append((label, confidence))
        best, count = Counter(lbl for lbl, _ in self.history).most_common(1)[0]
        mean_conf = float(np.mean([c for lbl, c in self.history if lbl == best]))
        if count >= self.min_ratio * self.window and mean_conf >= self.min_conf:
            return best, mean_conf
        return None, mean_conf

    def reset(self):
        self.history.clear()


def ensemble(preds: list[Prediction], classes: list[str], weights=None) -> Prediction:
    """Combina previsões de modelos com as mesmas ``classes`` pela média ponderada das probabilidades."""
    weights = weights or [1.0] * len(preds)
    probs = sum(w * p.probs for w, p in zip(weights, preds)) / sum(weights)
    i = int(np.argmax(probs))
    return Prediction(classes[i], float(probs[i]), probs)
