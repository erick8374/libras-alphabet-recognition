"""Interface gráfica do reconhecedor do alfabeto manual de Libras.

Janela principal (Tkinter):

* barra de ferramentas: webcam, imagem, vídeo, pasta (lote), pausar, salvar;
* visualização principal: quadro com o esqueleto da mão, o recorte e a letra
  (clique em uma etapa para vê-la ampliada; clique de novo para voltar);
* faixa com as 9 etapas do processamento de imagem (``preprocessing.py``);
* painel lateral com a letra reconhecida, a confiança, o top-3, a comparação
  entre os modelos, o histórico de palavras e os ajustes dos filtros;
* barra inferior com a palavra montada (soletração), botões e leitura em voz.

Atalhos: [espaço] espaço  [Backspace] apaga  [Del] limpa  [P] pausa
         [F] fala o texto  [Ctrl+O] abre imagem  [Ctrl+S] salva o quadro
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from classifier import (CNNClassifier, LandmarkClassifier, Prediction, TemporalSmoother,
                        landmarks_to_pixels, square_roi, square_roi_box)
from detector import HandLandmarks, draw_hand, imread, imwrite
from preprocessing import SKIN_METHODS, PreprocessConfig, Stage, apply_clahe, run_pipeline
from words import WordBuilder

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm", ".m4v"}

# Paleta da interface
BG = "#f4f5f7"
DARK = "#1f2430"
ACCENT = "#0a84ff"
OK = "#1f9d55"
MUTED = "#8a8f98"


# --------------------------------------------------------------------------- #
# Modelos e análise de um quadro
# --------------------------------------------------------------------------- #
def load_models(folder: Path, use_cuda: bool = False) -> dict:
    """Carrega todos os ``.onnx`` (com ``.json``) da pasta. MLP primeiro, depois CNN."""
    models = {}
    for onnx in sorted(folder.glob("*.onnx")):
        meta_path = onnx.with_suffix(".json")
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "input_size" in meta:
                models[f"CNN · {onnx.stem}"] = CNNClassifier(onnx, use_cuda=use_cuda)
            else:
                models[f"MLP · {onnx.stem}"] = LandmarkClassifier(onnx, use_cuda=use_cuda)
        except Exception as exc:  # modelo corrompido não deve derrubar a aplicação
            print(f"Aviso: não foi possível carregar {onnx.name}: {exc}")
    return dict(sorted(models.items(), key=lambda kv: (not kv[0].startswith("MLP"), kv[0])))


@dataclass
class Analysis:
    frame: np.ndarray
    landmarks: np.ndarray | None = None
    box: tuple[int, int, int] | None = None
    roi: np.ndarray | None = None
    stages: list[Stage] = field(default_factory=list)
    preds: dict[str, Prediction] = field(default_factory=dict)
    main: Prediction | None = None
    times: dict[str, float] = field(default_factory=dict)


class Recognizer:
    """Quadro BGR -> detecção da mão -> etapas de processamento -> previsões."""

    def __init__(self, models: dict, cfg: PreprocessConfig):
        self.models = models
        self.cfg = cfg
        self.main_name = next(iter(models))
        self.compare = True
        self._detectors: dict[bool, HandLandmarks] = {}

    def detector(self, video: bool) -> HandLandmarks:
        if video not in self._detectors:
            self._detectors[video] = HandLandmarks(video=video)
        return self._detectors[video]

    def analyze(self, frame: np.ndarray, video: bool) -> Analysis:
        cfg, a = self.cfg, Analysis(frame)
        t0 = time.perf_counter()
        det_in = apply_clahe(frame, cfg.clahe_clip, cfg.clahe_grid) if cfg.clahe_before_detect else frame
        lms, _ = self.detector(video)(det_in)
        a.times["mão"] = (time.perf_counter() - t0) * 1000

        if lms is None:
            # Sem mão: os filtros continuam visíveis, aplicados ao quadro inteiro reduzido.
            small = cv2.resize(frame, (320, int(320 * frame.shape[0] / frame.shape[1])))
            a.stages = run_pipeline(small, None, cfg)
            return a

        a.landmarks = lms
        a.box = square_roi_box(frame.shape, lms)
        a.roi = square_roi(frame, lms)
        if a.roi is not None:
            t1 = time.perf_counter()
            pts = landmarks_to_pixels(lms, frame.shape[1], frame.shape[0]) - np.array(a.box[:2], np.float32)
            a.stages = run_pipeline(a.roi, pts, cfg)
            a.times["filtros"] = (time.perf_counter() - t1) * 1000

        for name, clf in self.models.items():
            if name != self.main_name and not self.compare:
                continue
            if isinstance(clf, CNNClassifier):
                if a.roi is None:
                    continue
                a.preds[name] = clf.predict(a.roi)
            else:
                a.preds[name] = clf.predict(lms)
            a.times[name] = clf.last_inference_ms
        a.main = a.preds.get(self.main_name)
        return a


def annotate(a: Analysis, letter: str | None, skeleton: bool = True) -> np.ndarray:
    """Desenha esqueleto, caixa do recorte e a letra sobre uma cópia do quadro."""
    out = a.frame.copy()
    if a.landmarks is None:
        return out
    h, w = out.shape[:2]
    scale = max(1.0, w / 900)
    if skeleton:
        draw_hand(out, a.landmarks, thickness=max(1, int(2 * scale)))
    if a.box is not None:
        x, y, s = a.box
        color = (85, 157, 31) if letter else (180, 180, 180)
        cv2.rectangle(out, (x, y), (x + s, y + s), color, max(1, int(2 * scale)), cv2.LINE_AA)
        if a.main is not None:
            text = f"{letter or a.main.label} {a.main.confidence:.0%}"
            fs, th = 0.9 * scale, max(1, int(2 * scale))
            (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            ty = max(tht + 10, y - 8)
            cv2.rectangle(out, (x, ty - tht - 8), (x + tw + 12, ty + 6), color, -1)
            cv2.putText(out, text, (x + 6, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- #
# Leitura em voz (opcional: pyttsx3)
# --------------------------------------------------------------------------- #
class Speaker:
    """Fala textos numa thread separada, para não travar a interface."""

    def __init__(self):
        self.available = importlib.util.find_spec("pyttsx3") is not None
        self._q: queue.Queue[str] = queue.Queue()
        if self.available:
            threading.Thread(target=self._run, daemon=True).start()

    def say(self, text: str):
        if self.available and text.strip():
            self._q.put(text.strip())

    def _run(self):
        try:
            import comtypes  # Windows: a SAPI precisa do COM inicializado nesta thread

            comtypes.CoInitialize()
        except Exception:
            pass
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        for v in engine.getProperty("voices"):
            desc = f"{v.id} {v.name} {getattr(v, 'languages', '')}".lower()
            if "portug" in desc or "pt-br" in desc or "pt_br" in desc or "maria" in desc:
                engine.setProperty("voice", v.id)
                break
        while True:
            text = self._q.get()
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                print(f"Erro na leitura em voz: {exc}")


# --------------------------------------------------------------------------- #
# Utilitários de imagem para o Tk
# --------------------------------------------------------------------------- #
def to_photo(img: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    """Converte BGR/cinza do OpenCV em PhotoImage, cabendo em max_w x max_h."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h)
    if s != 1.0:
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return ImageTk.PhotoImage(Image.fromarray(img))


def _font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def stages_mosaic(stages: list[Stage], cell: int = 240, cols: int = 3) -> np.ndarray:
    """Monta uma prancha com todas as etapas e legendas (para relatório/slides)."""
    rows = (len(stages) + cols - 1) // cols
    cap = 44
    board = Image.new("RGB", (cols * cell, rows * (cell + cap)), (255, 255, 255))
    draw = ImageDraw.Draw(board)
    f1, f2 = _font(16), _font(12)
    for i, st in enumerate(stages):
        img = st.image if st.image.ndim == 3 else cv2.cvtColor(st.image, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        s = (cell - 8) / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        x0, y0 = (i % cols) * cell, (i // cols) * (cell + cap)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        board.paste(pil, (x0 + (cell - pil.width) // 2, y0 + 4 + (cell - 8 - pil.height) // 2))
        draw.text((x0 + 6, y0 + cell), st.name, fill=(20, 20, 20), font=f1)
        draw.text((x0 + 6, y0 + cell + 22), st.info, fill=(100, 100, 100), font=f2)
    return cv2.cvtColor(np.array(board), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- #
# Aplicação
# --------------------------------------------------------------------------- #
class App:
    def __init__(self, root: tk.Tk, models: dict, source: str | None = None):
        self.root = root
        self.cfg = PreprocessConfig()
        self.rec = Recognizer(models, self.cfg)
        reforco = [n for n in models if "reforco" in n]
        if reforco:  # MLP ajustado com mais dados, se estiver em models/
            self.rec.main_name = reforco[0]
        self.smoother = TemporalSmoother(window=10)
        self.words = WordBuilder()
        self.speaker = Speaker()

        self.mode = "idle"          # idle | camera | video | image | folder
        self.cap: cv2.VideoCapture | None = None
        self.paused = False
        self.still: np.ndarray | None = None
        self.source_name = ""
        self.video_fps = 30.0
        self.fps = 0.0
        self._t_last = time.perf_counter()
        self.last: Analysis | None = None
        self.last_letter: str | None = None
        self.view_stage: int | None = None
        self._refresh_job = None
        self._hist_count = 0
        self.batch: list[Path] = []
        self.batch_root: Path | None = None
        self.batch_idx = 0
        self.batch_rows: list[dict] = []

        self._build_style()
        self._build_menu()
        self._build_layout()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.after(100, lambda: self._warmup(source))
        self.root.after(30, self._loop)

    # ------------------------------------------------------------------ UI --
    def _build_style(self):
        self.root.title("Libras · Reconhecimento do alfabeto manual")
        # Medidas proporcionais à tela e à escala do Windows (100%, 125%, 150%...)
        self.ui = max(1.0, self.root.winfo_fpixels("1i") / 96.0)
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.side_w = int(min(380 * self.ui, sw * 0.3))
        self.thumb = int(max(64, min(150, (sw - self.side_w - 40 * self.ui) / 9 - 8 * self.ui)))
        self.root.geometry(f"{int(sw * 0.9)}x{int(sh * 0.85)}+10+10")
        self.root.minsize(int(900 * self.ui), int(600 * self.ui))
        try:
            self.root.state("zoomed")  # maximizada (Windows)
        except tk.TclError:
            pass
        self.root.configure(bg=BG)
        st = ttk.Style(self.root)
        st.theme_use("clam")
        base = ("Segoe UI", 10)
        st.configure(".", background=BG, font=base)
        st.configure("TLabelframe", background=BG)
        st.configure("TLabelframe.Label", background=BG, font=("Segoe UI", 10, "bold"))
        st.configure("Tool.TButton", padding=(6, 4))
        st.configure("Accent.TButton", padding=(6, 4), background=ACCENT, foreground="white")
        st.map("Accent.TButton", background=[("active", "#0066cc")])
        st.configure("Muted.TLabel", foreground=MUTED)
        st.configure("Big.TLabel", font=("Segoe UI", 12, "bold"))
        st.configure("Treeview", rowheight=int(22 * self.ui))
        st.configure("green.Horizontal.TProgressbar", background=OK)
        st.configure("blue.Horizontal.TProgressbar", background=ACCENT)

    def _build_menu(self):
        m = tk.Menu(self.root)
        arq = tk.Menu(m, tearoff=False)
        arq.add_command(label="Webcam", command=self.open_camera)
        arq.add_command(label="Abrir imagem…", accelerator="Ctrl+O", command=self.open_image)
        arq.add_command(label="Abrir vídeo…", command=self.open_video)
        arq.add_command(label="Abrir pasta (lote)…", command=self.open_folder)
        arq.add_separator()
        arq.add_command(label="Salvar quadro…", accelerator="Ctrl+S", command=self.save_frame)
        arq.add_command(label="Salvar etapas (prancha)…", command=self.save_stages)
        arq.add_command(label="Salvar texto e histórico…", command=self.save_text)
        arq.add_separator()
        arq.add_command(label="Sair", command=self.quit)
        m.add_cascade(label="Arquivo", menu=arq)
        aj = tk.Menu(m, tearoff=False)
        aj.add_command(label="Atalhos e uso", command=self._help)
        aj.add_command(label="Sobre", command=self._about)
        m.add_cascade(label="Ajuda", menu=aj)
        self.root.config(menu=m)

    def _build_layout(self):
        # Barra de ferramentas
        bar = ttk.Frame(self.root, padding=(10, 8, 10, 4))
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(bar, text="📷 Webcam", style="Accent.TButton", command=self.open_camera,
                   takefocus=False).pack(side=tk.LEFT)
        ttk.Label(bar, text=" câmera").pack(side=tk.LEFT)
        self.cam_index = tk.IntVar(value=0)
        ttk.Spinbox(bar, from_=0, to=9, width=3, textvariable=self.cam_index).pack(side=tk.LEFT, padx=(2, 10))
        for text, cmd in (("🖼 Imagem", self.open_image), ("🎞 Vídeo", self.open_video),
                          ("📁 Pasta", self.open_folder)):
            ttk.Button(bar, text=text, style="Tool.TButton", command=cmd, takefocus=False).pack(side=tk.LEFT, padx=2)
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        self.pause_btn = ttk.Button(bar, text="⏸ Pausar", style="Tool.TButton", command=self.toggle_pause,
                                    takefocus=False)
        self.pause_btn.pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="⏹ Parar", style="Tool.TButton", command=self.stop_source,
                   takefocus=False).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="💾 Quadro", style="Tool.TButton", command=self.save_frame,
                   takefocus=False).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="🧩 Etapas", style="Tool.TButton", command=self.save_stages,
                   takefocus=False).pack(side=tk.LEFT, padx=2)

        self.mirror_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Espelhar webcam", variable=self.mirror_var, takefocus=False).pack(side=tk.LEFT, padx=10)

        # Barra de status (embaixo de tudo)
        self.status = tk.StringVar(value="Pronto.")
        ttk.Label(self.root, textvariable=self.status, style="Muted.TLabel", padding=(10, 3),
                  anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)

        # Palavra montada
        wf = tk.Frame(self.root, bg=DARK, padx=14, pady=8)
        wf.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(4, 2))
        self.word_label = tk.Label(wf, text="▌", font=("Segoe UI", 22, "bold"), fg="white", bg=DARK, anchor="w")
        self.word_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        btns = tk.Frame(wf, bg=DARK)
        btns.pack(side=tk.RIGHT)
        for text, cmd in (("␣ Espaço", self.add_space), ("⌫ Apagar", self.backspace), ("✖ Limpar", self.clear_text),
                          ("🔊 Falar", self.speak_text), ("📋 Copiar", self.copy_text)):
            ttk.Button(btns, text=text, command=cmd, takefocus=False).pack(side=tk.LEFT, padx=2)
        self.hold_bar = ttk.Progressbar(self.root, style="green.Horizontal.TProgressbar", maximum=1.0)
        self.hold_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=10)

        body = ttk.Frame(self.root, padding=(10, 4))
        body.pack(fill=tk.BOTH, expand=True)

        # Painel lateral
        side = ttk.Frame(body, width=self.side_w)
        side.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        side.pack_propagate(False)
        self._build_side(side)

        # Área principal: visualização + etapas
        main = ttk.Frame(body)
        main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.view_title = ttk.Label(main, text="Quadro de entrada", style="Big.TLabel")
        self.view_title.pack(anchor=tk.W)
        self.view = tk.Label(main, bg=DARK, fg="#c9ccd3", font=("Segoe UI", 14),
                             text="Escolha uma entrada: webcam, imagem, vídeo ou pasta")
        self.view.pack(fill=tk.BOTH, expand=True, pady=(2, 6))
        self.view.bind("<Button-1>", lambda e: self._select_stage(None))

        ttk.Label(main, text="Etapas do processamento de imagem (clique para ampliar)",
                  style="Muted.TLabel").pack(anchor=tk.W)
        strip = ttk.Frame(main)
        strip.pack(fill=tk.X)
        self.thumbs, self.thumb_caps = [], []
        blank = ImageTk.PhotoImage(Image.new("RGB", (self.thumb, self.thumb), (60, 64, 72)))
        self._blank = blank
        for i in range(9):
            cell = ttk.Frame(strip)
            cell.pack(side=tk.LEFT, padx=2, expand=True)
            lbl = tk.Label(cell, image=blank, bg=DARK, bd=2, relief=tk.FLAT, cursor="hand2")
            lbl.pack()
            lbl.bind("<Button-1>", lambda e, k=i: self._select_stage(k))
            cap = ttk.Label(cell, text="—", style="Muted.TLabel", font=("Segoe UI", 8),
                            width=max(8, int(self.thumb / (6.5 * self.ui))), anchor=tk.CENTER)
            cap.pack()
            self.thumbs.append(lbl)
            self.thumb_caps.append(cap)

    def _build_side(self, side):
        # Letra reconhecida
        lf = ttk.LabelFrame(side, text="Letra reconhecida", padding=8)
        lf.pack(fill=tk.X)
        top = ttk.Frame(lf)
        top.pack(fill=tk.X)
        self.letter_label = tk.Label(top, text="–", font=("Segoe UI", 60, "bold"), fg=DARK, bg=BG, width=2)
        self.letter_label.pack(side=tk.LEFT)
        right = ttk.Frame(top)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))
        self.conf_text = ttk.Label(right, text="confiança: –")
        self.conf_text.pack(anchor=tk.W, pady=(14, 2))
        self.conf_bar = ttk.Progressbar(right, style="blue.Horizontal.TProgressbar", maximum=1.0)
        self.conf_bar.pack(fill=tk.X)
        self.state_text = ttk.Label(right, text="aguardando entrada", style="Muted.TLabel", wraplength=int(self.side_w * 0.55))
        self.state_text.pack(anchor=tk.W, pady=(6, 0))

        ttk.Label(lf, text="Top-3 do modelo principal", style="Muted.TLabel").pack(anchor=tk.W, pady=(6, 0))
        self.top_rows = []
        for _ in range(3):
            row = ttk.Frame(lf)
            row.pack(fill=tk.X, pady=1)
            l = ttk.Label(row, text="–", width=3, font=("Segoe UI", 11, "bold"))
            l.pack(side=tk.LEFT)
            b = ttk.Progressbar(row, maximum=1.0, style="blue.Horizontal.TProgressbar")
            b.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
            p = ttk.Label(row, text="", width=5)
            p.pack(side=tk.LEFT)
            self.top_rows.append((l, b, p))

        nb = ttk.Notebook(side)
        nb.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.notebook = nb

        # Aba: modelos e histórico
        t1 = ttk.Frame(nb, padding=6)
        nb.add(t1, text="Modelos")
        row = ttk.Frame(t1)
        row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(row, text="Modelo principal:").pack(side=tk.LEFT)
        self.model_var = tk.StringVar(value=self.rec.main_name)
        cb = ttk.Combobox(row, textvariable=self.model_var, values=list(self.rec.models), state="readonly")
        cb.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        cb.bind("<<ComboboxSelected>>", lambda e: self._on_model())
        self.compare_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(t1, text="Comparar com os outros modelos", variable=self.compare_var,
                        command=self._on_model, takefocus=False).pack(anchor=tk.W)
        self.cmp_tree = ttk.Treeview(t1, columns=("letra", "conf", "ms"), height=4)
        self.cmp_tree.heading("#0", text="Modelo")
        self.cmp_tree.heading("letra", text="Letra")
        self.cmp_tree.heading("conf", text="Conf.")
        self.cmp_tree.heading("ms", text="ms")
        u = self.ui
        self.cmp_tree.column("#0", width=int(150 * u), stretch=True)
        for c, w in (("letra", 45), ("conf", 50), ("ms", 45)):
            self.cmp_tree.column(c, width=int(w * u), anchor=tk.CENTER, stretch=False)
        self.cmp_tree.pack(fill=tk.X, pady=4)
        for name, clf in self.rec.models.items():
            self.cmp_tree.insert("", tk.END, iid=name, text=name, values=("–", "", ""))
        self.device_text = ttk.Label(t1, style="Muted.TLabel", wraplength=self.side_w - 30, text=self._device_info())
        self.device_text.pack(anchor=tk.W)

        ttk.Label(t1, text="Histórico de palavras", style="Big.TLabel").pack(anchor=tk.W, pady=(10, 2))
        hf = ttk.Frame(t1)
        hf.pack(fill=tk.BOTH, expand=True)
        self.history = tk.Listbox(hf, font=("Segoe UI", 12), activestyle="none", height=6)
        self.history.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.history.bind("<Double-Button-1>", lambda e: self._speak_history())
        sb = ttk.Scrollbar(hf, command=self.history.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.history.config(yscrollcommand=sb.set)
        opts = ttk.Frame(t1)
        opts.pack(fill=tk.X, pady=(4, 0))
        self.speak_letters = tk.BooleanVar(value=False)
        self.speak_words = tk.BooleanVar(value=True)
        st = "" if self.speaker.available else " (instale pyttsx3)"
        ttk.Checkbutton(opts, text="Falar letras", variable=self.speak_letters, takefocus=False).pack(side=tk.LEFT)
        ttk.Checkbutton(opts, text="Falar palavras" + st, variable=self.speak_words,
                        takefocus=False).pack(side=tk.LEFT, padx=8)

        # Aba: ajustes do processamento
        t2 = self._scrollable_tab(nb, "Processamento")
        self.vars = {}

        def scale(parent, key, label, lo, hi, val, res=1.0):
            row = ttk.Frame(parent)
            row.pack(fill=tk.X, pady=1)
            var = tk.DoubleVar(value=val)
            txt = ttk.Label(row, width=6)
            ttk.Label(row, text=label, width=17).pack(side=tk.LEFT)

            def show(*_):
                v = var.get()
                txt.config(text=f"{v:.1f}" if res < 1 else f"{int(round(v))}")
            ttk.Scale(row, from_=lo, to=hi, variable=var, command=lambda _v: show()).pack(
                side=tk.LEFT, fill=tk.X, expand=True)
            txt.pack(side=tk.LEFT)
            show()
            var.trace_add("write", lambda *_: self._on_settings())
            self.vars[key] = var

        def check(parent, key, label, val):
            var = tk.BooleanVar(value=val)
            ttk.Checkbutton(parent, text=label, variable=var, takefocus=False).pack(anchor=tk.W)
            var.trace_add("write", lambda *_: self._on_settings())
            self.vars[key] = var

        g = ttk.LabelFrame(t2, text="Realce (CLAHE)", padding=4)
        g.pack(fill=tk.X)
        scale(g, "clahe_clip", "Limite de contraste", 0.5, 8.0, self.cfg.clahe_clip, 0.1)
        scale(g, "clahe_grid", "Grade (blocos)", 2, 16, self.cfg.clahe_grid)
        check(g, "clahe_before_detect", "Aplicar CLAHE antes de detectar a mão", self.cfg.clahe_before_detect)

        g = ttk.LabelFrame(t2, text="Suavização e bordas", padding=4)
        g.pack(fill=tk.X, pady=(4, 0))
        scale(g, "blur_ksize", "Kernel gaussiano", 1, 15, self.cfg.blur_ksize)
        scale(g, "canny_low", "Canny inferior", 0, 255, self.cfg.canny_low)
        scale(g, "canny_high", "Canny superior", 0, 255, self.cfg.canny_high)

        g = ttk.LabelFrame(t2, text="Segmentação de pele e morfologia", padding=4)
        g.pack(fill=tk.X, pady=(4, 0))
        row = ttk.Frame(g)
        row.pack(fill=tk.X)
        ttk.Label(row, text="Método", width=17).pack(side=tk.LEFT)
        self.skin_var = tk.StringVar(value=self.cfg.skin_method)
        sk = ttk.Combobox(row, textvariable=self.skin_var, values=SKIN_METHODS, state="readonly", width=14)
        sk.pack(side=tk.LEFT)
        sk.bind("<<ComboboxSelected>>", lambda e: self._on_settings())
        scale(g, "skin_k", "Faixa adaptativa (σ)", 1.0, 5.0, self.cfg.skin_k, 0.1)
        scale(g, "morph_ksize", "Kernel morfológico", 1, 15, self.cfg.morph_ksize)
        scale(g, "morph_iter", "Iterações", 1, 4, self.cfg.morph_iter)
        check(g, "restrict_to_hand", "Limitar à região dos landmarks", self.cfg.restrict_to_hand)

        g = ttk.LabelFrame(t2, text="Reconhecimento", padding=4)
        g.pack(fill=tk.X, pady=(4, 0))
        scale(g, "window", "Janela de votos", 3, 20, self.smoother.window)
        scale(g, "hold", "Quadros p/ confirmar", 4, 30, self.words.hold)
        check(g, "skeleton", "Desenhar esqueleto da mão", True)
        ttk.Button(t2, text="Restaurar padrões", command=self._reset_settings, takefocus=False).pack(
            anchor=tk.E, pady=6)

        # Aba: lote (pasta)
        t3 = ttk.Frame(nb, padding=6)
        nb.add(t3, text="Lote")
        self.batch_summary = ttk.Label(t3, text="Abra uma pasta de imagens. Se as subpastas tiverem o nome "
                                                "da letra (A/, B/, …), a acurácia é calculada.",
                                       wraplength=self.side_w - 30)
        self.batch_summary.pack(anchor=tk.W)
        tf = ttk.Frame(t3)
        tf.pack(fill=tk.BOTH, expand=True, pady=4)
        self.batch_tree = ttk.Treeview(tf, columns=("real", "prev", "conf", "ok"), height=10)
        self.batch_tree.heading("#0", text="Arquivo")
        for c, t, w in (("real", "Real", 40), ("prev", "Prev.", 55), ("conf", "Conf.", 50), ("ok", "", 26)):
            self.batch_tree.heading(c, text=t)
            self.batch_tree.column(c, width=int(w * self.ui), anchor=tk.CENTER, stretch=False)
        self.batch_tree.column("#0", width=int(130 * self.ui), stretch=True)
        self.batch_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(tf, command=self.batch_tree.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.batch_tree.config(yscrollcommand=sb.set)
        self.batch_tree.tag_configure("bad", foreground="#c0392b")
        self.batch_tree.tag_configure("good", foreground=OK)
        self.batch_tree.bind("<<TreeviewSelect>>", lambda e: self._batch_show())
        ttk.Button(t3, text="Exportar resultados (CSV)…", command=self.export_batch, takefocus=False).pack(anchor=tk.E)

    def _scrollable_tab(self, nb: ttk.Notebook, title: str) -> ttk.Frame:
        """Aba com barra de rolagem vertical (os ajustes não cabem em telas baixas)."""
        outer = ttk.Frame(nb)
        nb.add(outer, text=title)
        canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas, padding=6)
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        def wheel(e):
            canvas.yview_scroll(int(-e.delta / 120), "units")
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))
        return inner

    def _bind_keys(self):
        def guard(fn):
            def handler(event):
                if event.widget.winfo_class() in ("TSpinbox", "TCombobox", "TEntry", "Entry", "Spinbox"):
                    return None
                fn()
                return "break"
            return handler

        self.root.bind("<space>", guard(self.add_space))
        self.root.bind("<BackSpace>", guard(self.backspace))
        self.root.bind("<Delete>", guard(self.clear_text))
        self.root.bind("<p>", guard(self.toggle_pause))
        self.root.bind("<f>", guard(self.speak_text))
        self.root.bind("<Control-o>", lambda e: self.open_image())
        self.root.bind("<Control-s>", lambda e: self.save_frame())

    # --------------------------------------------------------- entradas ----
    def _warmup(self, source: str | None):
        self.status.set("Carregando o detector de mãos (MediaPipe)…")
        self.root.update_idletasks()
        try:
            self.rec.detector(True)
            self.rec.detector(False)
        except Exception as exc:
            messagebox.showerror("MediaPipe", f"Não foi possível iniciar o detector de mãos:\n{exc}\n\n"
                                              "Na primeira execução é preciso internet para baixar o modelo.")
            self.status.set("Erro ao carregar o MediaPipe.")
            return
        self.status.set("Pronto. Escolha uma entrada.")
        if source:
            p = Path(source)
            if source.isdigit():
                self.cam_index.set(int(source))
                self.open_camera()
            elif p.is_dir():
                self.open_folder(p)
            elif p.suffix.lower() in IMAGE_EXTS:
                self.open_image(p)
            else:
                self.open_video(p)

    def stop_source(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = None
        self.mode = "idle" if self.still is None else "image"
        self.paused = False
        self.pause_btn.config(text="⏸ Pausar")
        self.smoother.reset()

    def _start(self, mode: str, name: str):
        self.stop_source()
        self.mode, self.source_name = mode, name
        self.still = None
        self.view_stage = None
        self.smoother.reset()

    def open_camera(self):
        idx = int(self.cam_index.get())
        self._start("camera", f"webcam {idx}")
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            self.mode = "idle"
            messagebox.showerror("Webcam", f"Não foi possível abrir a câmera {idx}.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap = cap
        self.status.set(f"Webcam {idx} aberta. Mostre a mão; a letra entra na palavra ao ficar estável.")

    def open_video(self, path: Path | None = None):
        path = path or self._ask_file("Abrir vídeo", [("Vídeos", " ".join(f"*{e}" for e in VIDEO_EXTS)),
                                                      ("Todos", "*.*")])
        if not path:
            return
        self._start("video", Path(path).name)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            self.mode = "idle"
            messagebox.showerror("Vídeo", f"Não foi possível abrir:\n{path}")
            return
        self.cap = cap
        self.video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.status.set(f"Vídeo: {Path(path).name} ({self.video_fps:.0f} FPS)")

    def open_image(self, path: Path | None = None):
        path = path or self._ask_file("Abrir imagem", [("Imagens", " ".join(f"*{e}" for e in IMAGE_EXTS)),
                                                       ("Todos", "*.*")])
        if not path:
            return
        img = imread(Path(path))
        if img is None:
            messagebox.showerror("Imagem", f"Não foi possível ler a imagem:\n{path}")
            return
        self._start("image", Path(path).name)
        self.still = img
        self._process(img, live=False)
        self.status.set(f"Imagem: {Path(path).name} ({img.shape[1]}x{img.shape[0]}). "
                        "Ajuste os filtros na aba Processamento.")

    def open_folder(self, folder: Path | None = None):
        folder = folder or filedialog.askdirectory(title="Abrir pasta de imagens")
        if not folder:
            return
        folder = Path(folder)
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            messagebox.showwarning("Pasta", "Nenhuma imagem encontrada nessa pasta.")
            return
        self._start("folder", folder.name)
        self.batch, self.batch_root, self.batch_idx, self.batch_rows = paths, folder, 0, []
        self.batch_tree.delete(*self.batch_tree.get_children())
        self.notebook.select(2)
        self.status.set(f"Processando {len(paths)} imagens de {folder.name}…")
        self.root.after(1, self._batch_step)

    def _ask_file(self, title, types):
        p = filedialog.askopenfilename(title=title, filetypes=types)
        return Path(p) if p else None

    def toggle_pause(self):
        if self.mode not in ("camera", "video"):
            return
        self.paused = not self.paused
        self.pause_btn.config(text="▶ Continuar" if self.paused else "⏸ Pausar")
        if self.paused and self.last is not None:
            self.still = self.last.frame
        elif not self.paused:
            self.still = None
            self.smoother.reset()

    # ------------------------------------------------------ processamento --
    def _loop(self):
        delay = 30
        if self.mode in ("camera", "video") and self.cap is not None and not self.paused:
            t0 = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok:
                if self.mode == "video":
                    self.status.set("Fim do vídeo.")
                    self.paused = True
                    self.still = self.last.frame if self.last else None
                    self.pause_btn.config(text="▶ Continuar")
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                else:
                    self.status.set("A webcam parou de enviar imagens.")
                    self.stop_source()
            else:
                if self.mode == "camera" and self.mirror_var.get():
                    frame = cv2.flip(frame, 1)
                self._process(frame, live=True)
                now = time.perf_counter()
                self.fps = 0.9 * self.fps + 0.1 / max(now - self._t_last, 1e-6)
                self._t_last = now
                spent = (now - t0) * 1000
                delay = max(1, int(1000 / self.video_fps - spent)) if self.mode == "video" else 1
        self.root.after(delay, self._loop)

    def _process(self, frame: np.ndarray, live: bool):
        a = self.rec.analyze(frame, video=live)
        if live:
            main = a.main
            letter, _ = self.smoother.update(main.label if main else None, main.confidence if main else 0.0)
            if self.words.update(letter, a.landmarks is not None):
                self._on_letter_added(letter)
            self._check_history()
        else:
            letter = a.main.label if a.main else None  # imagem única: sem voto temporal
        self.last, self.last_letter = a, letter
        self._render()

    def _render(self):
        a, letter = self.last, self.last_letter
        if a is None:
            return
        # Visualização principal
        if self.view_stage is not None and self.view_stage < len(a.stages):
            st = a.stages[self.view_stage]
            img, title = st.image, f"{st.name} — {st.info}"
        else:
            img, title = annotate(a, letter, bool(self.vars["skeleton"].get())), f"Quadro de entrada · {self.source_name}"
        self.view_title.config(text=title)
        vw, vh = max(self.view.winfo_width(), 320), max(self.view.winfo_height(), 240)
        photo = to_photo(img, vw - 4, vh - 4)
        self.view.config(image=photo, text="")
        self.view.image = photo

        # Etapas
        for i, (lbl, cap) in enumerate(zip(self.thumbs, self.thumb_caps)):
            if i < len(a.stages):
                ph = to_photo(a.stages[i].image, self.thumb, self.thumb)
                lbl.config(image=ph, highlightthickness=0,
                           bg=ACCENT if i == self.view_stage else DARK)
                lbl.image = ph
                cap.config(text=a.stages[i].name)
            else:
                lbl.config(image=self._blank)
                cap.config(text="—")

        # Letra, confiança e top-3
        main = a.main
        if main is None:
            self.letter_label.config(text="–", fg=MUTED)
            self.conf_text.config(text="confiança: –")
            self.conf_bar["value"] = 0
            self.state_text.config(text="nenhuma mão detectada" if a.landmarks is None else "recorte inválido")
            for l, b, p in self.top_rows:
                l.config(text="–")
                b["value"] = 0
                p.config(text="")
        else:
            self.letter_label.config(text=letter or main.label, fg=OK if letter else MUTED)
            self.conf_text.config(text=f"confiança: {main.confidence:.1%}")
            self.conf_bar["value"] = main.confidence
            self.state_text.config(text="letra estável" if letter else "estabilizando…")
            clf = self.rec.models[self.rec.main_name]
            for (l, b, p), (lab, prob) in zip(self.top_rows, clf.top_k(main.probs, 3)):
                l.config(text=lab)
                b["value"] = prob
                p.config(text=f"{prob:.0%}")

        # Comparação entre modelos
        for name in self.rec.models:
            pr = a.preds.get(name)
            vals = (pr.label, f"{pr.confidence:.0%}", f"{a.times.get(name, 0):.1f}") if pr else ("–", "", "")
            self.cmp_tree.item(name, values=vals, tags=("main",) if name == self.rec.main_name else ())
        self.cmp_tree.tag_configure("main", background="#e3f0ff")

        # Palavra e status
        self.word_label.config(text=self.words.text + "▌")
        self.hold_bar["value"] = self.words.progress() if self.mode in ("camera", "video") else 0
        if self.mode in ("camera", "video") and not self.paused:
            t = "  ".join(f"{k} {v:.0f} ms" for k, v in a.times.items() if k in ("mão", "filtros"))
            self.status.set(f"{self.source_name} · {self.fps:4.1f} FPS · {t} · "
                            f"modelo {self.rec.main_name} {a.times.get(self.rec.main_name, 0):.1f} ms")

    def _reprocess_still(self):
        self._refresh_job = None
        if self.still is not None:
            self._process(self.still, live=False)
        elif self.last is not None:
            self._render()

    def _schedule_refresh(self):
        if self._refresh_job is not None:
            self.root.after_cancel(self._refresh_job)
        self._refresh_job = self.root.after(60, self._reprocess_still)

    # --------------------------------------------------------- lote ---------
    def _batch_truth(self, path: Path) -> str | None:
        name = path.parent.name.upper()
        return name if len(name) == 1 and name.isalpha() and path.parent != self.batch_root else None

    def _batch_step(self):
        if self.mode != "folder" or self.batch_idx >= len(self.batch):
            self._batch_update_summary(done=True)
            return
        i, path = self.batch_idx, self.batch[self.batch_idx]
        img = imread(path)
        row = {"arquivo": str(path.relative_to(self.batch_root)), "real": self._batch_truth(path),
               "prevista": None, "confianca": None}
        if img is not None:
            self.last = self.rec.analyze(img, video=False)
            self.last_letter = self.last.main.label if self.last.main else None
            self.still = img
            self._render()
            if self.last.main is not None:
                row["prevista"], row["confianca"] = self.last.main.label, self.last.main.confidence
        ok = row["real"] is not None and row["prevista"] == row["real"]
        mark = "" if row["real"] is None else ("✓" if ok else "✗")
        tag = () if row["real"] is None else (("good",) if ok else ("bad",))
        self.batch_tree.insert("", tk.END, iid=str(i), text=path.name, tags=tag,
                               values=(row["real"] or "–", row["prevista"] or "sem mão",
                                       f"{row['confianca']:.0%}" if row["confianca"] is not None else "", mark))
        self.batch_tree.see(str(i))
        self.batch_rows.append(row)
        self.batch_idx += 1
        self._batch_update_summary()
        self.root.after(1, self._batch_step)

    def _batch_update_summary(self, done: bool = False):
        rows = self.batch_rows
        n = len(rows)
        if not n:
            return
        det = sum(r["prevista"] is not None for r in rows)
        classes = set(self.rec.models[self.rec.main_name].classes)
        lab = [r for r in rows if r["real"] in classes]
        txt = f"{'Concluído' if done else 'Processando'}: {n}/{len(self.batch)} imagens · mão em {det} ({det / n:.0%})"
        if lab:
            hit = sum(r["prevista"] == r["real"] for r in lab)
            lab_det = [r for r in lab if r["prevista"] is not None]
            hit_det = sum(r["prevista"] == r["real"] for r in lab_det)
            txt += f"\nAcurácia: {hit / len(lab):.1%} de {len(lab)} rotuladas"
            if lab_det:
                txt += f" · {hit_det / len(lab_det):.1%} entre as com mão detectada"
        self.batch_summary.config(text=txt)
        if done:
            self.status.set(txt.replace("\n", " · "))

    def _batch_show(self):
        sel = self.batch_tree.selection()
        if not sel or self.mode != "folder" or self.batch_idx < len(self.batch):
            return  # durante o processamento a seleção seria sobrescrita
        path = self.batch[int(sel[0])]
        img = imread(path)
        if img is not None:
            self.still = img
            self.source_name = path.name
            self._process(img, live=False)

    def export_batch(self):
        if not self.batch_rows:
            messagebox.showinfo("Lote", "Nenhum resultado para exportar.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                         initialfile="resultados_lote.csv")
        if not p:
            return
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["arquivo", "real", "prevista", "confianca", "acerto"])
            w.writeheader()
            for r in self.batch_rows:
                acerto = "" if r["real"] is None else int(r["prevista"] == r["real"])
                w.writerow({**r, "confianca": f"{r['confianca']:.4f}" if r["confianca"] is not None else "",
                            "acerto": acerto})
        self.status.set(f"Resultados salvos em {p}")

    # --------------------------------------------------- palavra e voz ------
    def _on_letter_added(self, letter: str):
        if self.speak_letters.get():
            self.speaker.say(letter)
        self.word_label.config(fg="#7CFC9A")
        self.root.after(250, lambda: self.word_label.config(fg="white"))

    def _check_history(self, record: bool = True):
        done = [w for w in self.words.text.split(" ")[:-1] if w]
        if record and len(done) > self._hist_count:
            for w in done[self._hist_count:]:
                self.history.insert(tk.END, w)
                self.history.see(tk.END)
                if self.speak_words.get():
                    self.speaker.say(w)
        self._hist_count = len(done)

    def add_space(self):
        self.words.add_space()
        self._check_history()
        self._refresh_word()

    def backspace(self):
        self.words.backspace()
        self._check_history(record=False)
        self._refresh_word()

    def clear_text(self):
        last = self.words.text.strip().split(" ")[-1] if self.words.text.strip() else ""
        if last and not self.words.text.endswith(" "):
            self.history.insert(tk.END, last)
        self.words.clear()
        self._hist_count = 0
        self._refresh_word()

    def _refresh_word(self):
        self.word_label.config(text=self.words.text + "▌")

    def speak_text(self):
        if not self.speaker.available:
            messagebox.showinfo("Leitura em voz", "Instale o pacote pyttsx3: pip install pyttsx3")
            return
        self.speaker.say(self.words.text)

    def _speak_history(self):
        sel = self.history.curselection()
        if sel:
            self.speaker.say(self.history.get(sel[0]))

    def copy_text(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.words.text.strip())
        self.status.set("Texto copiado para a área de transferência.")

    # ------------------------------------------------------------ salvar ----
    def save_frame(self):
        if self.last is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", initialfile="quadro_libras.png",
                                         filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if p:
            imwrite(Path(p), annotate(self.last, self.last_letter, bool(self.vars["skeleton"].get())))
            self.status.set(f"Quadro salvo em {p}")

    def save_stages(self):
        if self.last is None or not self.last.stages:
            messagebox.showinfo("Etapas", "Ainda não há etapas para salvar.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", initialfile="etapas_processamento.png",
                                         filetypes=[("PNG", "*.png")])
        if p:
            imwrite(Path(p), stages_mosaic(self.last.stages))
            self.status.set(f"Prancha das etapas salva em {p}")

    def save_text(self):
        p = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="texto_libras.txt",
                                         filetypes=[("Texto", "*.txt")])
        if p:
            lines = ["Texto atual:", self.words.text.strip(), "", "Histórico:"] + list(self.history.get(0, tk.END))
            Path(p).write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.status.set(f"Texto salvo em {p}")

    # ------------------------------------------------------- ajustes --------
    def _on_settings(self):
        v = self.vars
        c = self.cfg
        c.clahe_clip = float(v["clahe_clip"].get())
        c.clahe_grid = int(round(v["clahe_grid"].get()))
        c.clahe_before_detect = bool(v["clahe_before_detect"].get())
        c.blur_ksize = int(round(v["blur_ksize"].get())) | 1
        c.canny_low = int(round(v["canny_low"].get()))
        c.canny_high = int(round(v["canny_high"].get()))
        c.skin_method = self.skin_var.get()
        c.skin_k = float(v["skin_k"].get())
        c.morph_ksize = int(round(v["morph_ksize"].get()))
        c.morph_iter = int(round(v["morph_iter"].get()))
        c.restrict_to_hand = bool(v["restrict_to_hand"].get())
        window = int(round(v["window"].get()))
        if window != self.smoother.window:
            self.smoother = TemporalSmoother(window=window)
        self.words.hold = int(round(v["hold"].get()))
        if self.mode not in ("camera", "video") or self.paused:
            self._schedule_refresh()

    def _reset_settings(self):
        d = PreprocessConfig()
        for key in ("clahe_clip", "clahe_grid", "blur_ksize", "canny_low", "canny_high", "skin_k",
                    "morph_ksize", "morph_iter"):
            self.vars[key].set(getattr(d, key))
        self.vars["clahe_before_detect"].set(d.clahe_before_detect)
        self.vars["restrict_to_hand"].set(d.restrict_to_hand)
        self.vars["window"].set(10)
        self.vars["hold"].set(12)
        self.vars["skeleton"].set(True)
        self.skin_var.set(d.skin_method)
        self._on_settings()

    def _on_model(self):
        self.rec.main_name = self.model_var.get()
        self.rec.compare = bool(self.compare_var.get())
        self.smoother.reset()
        if self.mode not in ("camera", "video") or self.paused:
            self._schedule_refresh()

    def _select_stage(self, idx: int | None):
        self.view_stage = None if idx is None or idx == self.view_stage else idx
        self._render()

    def _device_info(self) -> str:
        devs = {clf.device for clf in self.rec.models.values()}
        return (f"Inferência: OpenCV {cv2.__version__} · cv2.dnn · {', '.join(sorted(devs))}. "
                "Todos os modelos rodam em ONNX pelo módulo DNN do OpenCV.")

    def _help(self):
        messagebox.showinfo("Atalhos e uso", __doc__.split("Atalhos:")[0].strip().split("\n\n", 1)[1] +
                            "\n\nAtalhos:" + __doc__.split("Atalhos:")[1] +
                            "\n\nUma letra entra na palavra depois de ficar estável por alguns quadros. "
                            "Para repetir a mesma letra, mexa a mão ou tire-a do quadro. "
                            "Sem mão por 1,5 s, entra um espaço.")

    def _about(self):
        messagebox.showinfo("Sobre", "Reconhecimento do alfabeto manual de Libras\n"
                                     "CCC309 – Processamento de Imagens e Visão Computacional (UPF, 2026/2)\n\n"
                                     "Érick L. de Paula · Ana V. R. Vagner · Pedro K. dos Santos")

    def quit(self):
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


def run(source: str | None = None, use_cuda: bool = False, models_dir: Path = MODELS_DIR):
    models = load_models(models_dir, use_cuda)
    try:  # nitidez em telas com escala (Windows); precisa vir antes de criar a janela
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    if not models:
        root.withdraw()
        messagebox.showerror("Modelos", f"Nenhum modelo .onnx (com .json) encontrado em:\n{models_dir}")
        root.destroy()
        return
    App(root, models, source)
    root.mainloop()
