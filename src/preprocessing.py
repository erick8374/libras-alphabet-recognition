"""Processamento de imagem aplicado ao recorte da mão (ROI).

Cada etapa é uma função pequena do OpenCV, e ``run_pipeline`` devolve todas
elas em ordem para serem mostradas na interface:

    ROI -> CLAHE (realce de contraste no canal L do Lab)
        -> histograma antes x depois
        -> suavização gaussiana
        -> segmentação de pele (YCrCb, HSV, combinada ou adaptativa)
        -> morfologia (abertura, fechamento, maior componente, preenchimento)
        -> mão segmentada (máscara aplicada)
        -> bordas (Canny)
        -> redimensionamento e normalização de intensidade

A segmentação "adaptativa" é a mais robusta: em vez de faixas fixas de cor,
ela mede a cor da pele da própria pessoa dentro da palma (polígono formado
pelos landmarks do MediaPipe) e monta a faixa de Cr/Cb a partir da média e do
desvio padrão desses pixels. Assim funciona para diferentes tons de pele e
iluminações.

A classificação usa os landmarks (MLP) e o recorte original (CNN). O CLAHE
também pode ser aplicado ao quadro inteiro antes da detecção da mão
(``PreprocessConfig.clahe_before_detect``), o que ajuda em cenas escuras.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from detector import HAND_CONNECTIONS

SKIN_METHODS = ("adaptativa", "ycrcb", "hsv", "ycrcb+hsv")

# Landmarks que contornam a palma (punho e base dos dedos).
PALM_IDX = (0, 1, 5, 9, 13, 17)


@dataclass
class PreprocessConfig:
    clahe_clip: float = 2.0          # limite de contraste do CLAHE
    clahe_grid: int = 8              # blocos por lado
    clahe_before_detect: bool = False
    blur_ksize: int = 5              # kernel gaussiano (ímpar; 1 = desligado)
    skin_method: str = "adaptativa"
    skin_k: float = 2.5              # largura da faixa adaptativa, em desvios padrão
    morph_ksize: int = 5             # elemento estruturante elíptico
    morph_iter: int = 2
    restrict_to_hand: bool = True    # limita a máscara à região dos landmarks
    canny_low: int = 50
    canny_high: int = 150
    out_size: int = 128


@dataclass
class Stage:
    name: str
    image: np.ndarray                # BGR ou cinza, pronto para exibir
    info: str = ""


# --------------------------------------------------------------------------- #
# Realce
# --------------------------------------------------------------------------- #
def apply_clahe(bgr: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """CLAHE no canal de luminância (L do Lab), sem alterar as cores."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=max(clip, 0.1), tileGridSize=(grid, grid))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def histogram_plot(before: np.ndarray, after: np.ndarray, size=(256, 160)) -> np.ndarray:
    """Desenha os histogramas de luminância antes (cinza) e depois (amarelo) do realce."""
    w, h = size
    img = np.full((h, w, 3), 30, np.uint8)
    for src, color in ((before, (170, 170, 170)), (after, (0, 220, 255))):
        gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY) if src.ndim == 3 else src
        hist = cv2.calcHist([gray], [0], None, [w], [0, 256]).ravel()
        hist = hist / max(hist.max(), 1.0) * (h - 10)
        pts = np.column_stack([np.arange(w), h - 1 - hist]).astype(np.int32)
        cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA)
    cv2.putText(img, "antes", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(img, "depois", (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 255), 1, cv2.LINE_AA)
    return img


def smooth(bgr: np.ndarray, ksize: int) -> np.ndarray:
    k = max(1, int(ksize) | 1)  # força ímpar
    return cv2.GaussianBlur(bgr, (k, k), 0) if k > 1 else bgr.copy()


# --------------------------------------------------------------------------- #
# Segmentação de pele
# --------------------------------------------------------------------------- #
def skin_mask_ycrcb(bgr: np.ndarray) -> np.ndarray:
    """Faixa clássica de pele no espaço YCrCb (independe do brilho Y)."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))


def skin_mask_hsv(bgr: np.ndarray) -> np.ndarray:
    """Faixa de pele no HSV; o matiz vermelho "dá a volta", por isso duas faixas."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    low = cv2.inRange(hsv, (0, 30, 60), (25, 200, 255))
    high = cv2.inRange(hsv, (165, 30, 60), (179, 200, 255))
    return cv2.bitwise_or(low, high)


def palm_mask(shape, pts: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts[list(PALM_IDX)].astype(np.int32)), 255)
    return mask


def skin_mask_adaptive(bgr: np.ndarray, pts: np.ndarray | None, k: float = 2.5) -> tuple[np.ndarray, str]:
    """Faixa de Cr/Cb estimada a partir dos pixels da palma (média ± k·desvio)."""
    if pts is None:
        return skin_mask_ycrcb(bgr), "sem landmarks: YCrCb fixo"
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    palm = palm_mask(bgr.shape, pts)
    palm = cv2.erode(palm, np.ones((5, 5), np.uint8))  # evita a borda da palma
    samples = ycrcb[palm > 0]
    if len(samples) < 30:
        return skin_mask_ycrcb(bgr), "palma pequena: YCrCb fixo"
    mean, std = samples[:, 1:].mean(axis=0), samples[:, 1:].std(axis=0)
    half = np.maximum(k * std, 8.0)  # largura mínima, para não ficar estreita demais
    lo, hi = np.clip(mean - half, 0, 255), np.clip(mean + half, 0, 255)
    mask = cv2.inRange(ycrcb, (0, int(lo[0]), int(lo[1])), (255, int(hi[0]), int(hi[1])))
    return mask, f"Cr {lo[0]:.0f}-{hi[0]:.0f}  Cb {lo[1]:.0f}-{hi[1]:.0f}"


def skin_mask(bgr: np.ndarray, method: str, pts: np.ndarray | None = None,
              k: float = 2.5) -> tuple[np.ndarray, str]:
    if method == "adaptativa":
        return skin_mask_adaptive(bgr, pts, k)
    if method == "hsv":
        return skin_mask_hsv(bgr), "H 0-25 / 165-179"
    if method == "ycrcb+hsv":
        return cv2.bitwise_and(skin_mask_ycrcb(bgr), skin_mask_hsv(bgr)), "interseção"
    return skin_mask_ycrcb(bgr), "Cr 133-173  Cb 77-127"


def hand_region(shape, pts: np.ndarray, dilate: float = 0.12) -> np.ndarray:
    """Região plausível da mão: envoltória convexa dos landmarks + esqueleto, dilatada."""
    mask = np.zeros(shape[:2], np.uint8)
    p = pts.astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(p), 255)
    thick = max(3, int(0.06 * shape[0]))
    for a, b in HAND_CONNECTIONS:
        cv2.line(mask, tuple(p[a]), tuple(p[b]), 255, thick)
    k = max(3, int(dilate * shape[0]) | 1)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def clean_mask(mask: np.ndarray, ksize: int = 5, iters: int = 2,
               region: np.ndarray | None = None) -> np.ndarray:
    """Abertura (tira ruído) + fechamento (fecha buracos), maior componente e preenchimento."""
    k = max(1, int(ksize))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iters)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=iters)
    if region is not None:
        m = cv2.bitwise_and(m, region)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:  # fica só com o maior componente (a mão)
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(labels == biggest, 255, 0).astype(np.uint8)
    # Preenche buracos internos: flood fill a partir da borda e inverte
    flood = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(m, holes)


# --------------------------------------------------------------------------- #
# Bordas e normalização
# --------------------------------------------------------------------------- #
def edges(bgr: np.ndarray, low: int, high: int) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, low, high)


def normalize(bgr: np.ndarray, size: int) -> np.ndarray:
    """Redimensiona para ``size`` x ``size`` e estica as intensidades para 0..255."""
    img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)


# --------------------------------------------------------------------------- #
# Pipeline completo
# --------------------------------------------------------------------------- #
def run_pipeline(roi: np.ndarray, pts: np.ndarray | None, cfg: PreprocessConfig) -> list[Stage]:
    """Aplica todas as etapas ao recorte da mão.

    ``pts``: 21 landmarks em pixels, já no sistema de coordenadas do recorte
    (ou ``None``). Retorna a lista de etapas na ordem em que são aplicadas.
    """
    enhanced = apply_clahe(roi, cfg.clahe_clip, cfg.clahe_grid)
    blurred = smooth(enhanced, cfg.blur_ksize)
    raw_mask, skin_info = skin_mask(blurred, cfg.skin_method, pts, cfg.skin_k)
    region = hand_region(roi.shape, pts) if (cfg.restrict_to_hand and pts is not None) else None
    mask = clean_mask(raw_mask, cfg.morph_ksize, cfg.morph_iter, region)
    segmented = cv2.bitwise_and(enhanced, enhanced, mask=mask)
    edge = edges(blurred, cfg.canny_low, cfg.canny_high)
    edge_vis = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
    edge_vis[mask > 0] = (edge_vis[mask > 0] * 0.6 + np.array([0, 90, 0])).astype(np.uint8)
    norm = normalize(segmented, cfg.out_size)

    area = 100.0 * np.count_nonzero(mask) / mask.size
    return [
        Stage("1. Recorte (ROI)", roi, f"{roi.shape[1]}x{roi.shape[0]} px"),
        Stage("2. CLAHE", enhanced, f"clip {cfg.clahe_clip:.1f}, grade {cfg.clahe_grid}"),
        Stage("3. Histograma", histogram_plot(roi, enhanced), "luminância antes x depois"),
        Stage("4. Suavização", blurred, f"Gaussiano {max(1, cfg.blur_ksize | 1)}x{max(1, cfg.blur_ksize | 1)}"),
        Stage("5. Pele", raw_mask, f"{cfg.skin_method}: {skin_info}"),
        Stage("6. Morfologia", mask, f"kernel {cfg.morph_ksize}, {cfg.morph_iter}x; área {area:.0f}%"),
        Stage("7. Mão segmentada", segmented, "máscara aplicada"),
        Stage("8. Bordas (Canny)", edge_vis, f"limiares {cfg.canny_low}/{cfg.canny_high}"),
        Stage("9. Normalizada", norm, f"{cfg.out_size}x{cfg.out_size}, min-max"),
    ]
