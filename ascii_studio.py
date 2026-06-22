"""
AI Webcam ASCII Studio  v4
- Fixed segmentation for mediapipe 0.10.x (uses confidence_masks[1])
- Auto-downloads selfie_segmenter.tflite on first run
- High quality ASCII (70-char gradient, CLAHE, Lanczos4, unsharp mask)
- Image-to-ASCII mode
"""

import threading
import time
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

# ── mediapipe ─────────────────────────────────────────────────────────────
MEDIAPIPE_OK = False
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_OK = True
except Exception as e:
    print(f"[mediapipe] not available: {e}")

# --------------------------------------------------------------------------
# Model auto-download
# --------------------------------------------------------------------------
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "image_segmenter/selfie_segmenter/float16/latest/"
              "selfie_segmenter.tflite")
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "selfie_segmenter.tflite"
)

def ensure_model() -> bool:
    """Download model if missing. Returns True when model is ready."""
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 10_000:
        return True
    print(f"[model] downloading to {MODEL_PATH} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[model] downloaded {os.path.getsize(MODEL_PATH):,} bytes")
        return True
    except Exception as e:
        print(f"[model] download failed: {e}")
        return False

# --------------------------------------------------------------------------
# ASCII constants
# --------------------------------------------------------------------------
ASCII_GRADIENT = (
    "$@B%8&WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,\"^`'. "
)
ASCII_LUT = np.array(list(ASCII_GRADIENT))
N_CHARS   = len(ASCII_LUT)

FILTER_MODES = ["Normal", "Cartoon", "Edge", "Cyberpunk"]
SEG_MODES    = ["Full Frame", "Person Only", "Background Removed", "Cyber Mask"]

PROC_W, PROC_H = 320, 240
CHAR_ASPECT    = 0.52
SEG_EVERY_N    = 4

# --------------------------------------------------------------------------
# ASCII engine
# --------------------------------------------------------------------------
class AsciiEngine:
    @staticmethod
    def convert(frame_bgr: np.ndarray, cols: int,
                contrast: float = 1.3, sharpen: bool = True) -> str:
        h, w  = frame_bgr.shape[:2]
        rows  = max(1, int(cols * (h / w) * CHAR_ASPECT))
        small = cv2.resize(frame_bgr, (cols, rows),
                           interpolation=cv2.INTER_LANCZOS4)
        if sharpen:
            blur  = cv2.GaussianBlur(small, (0, 0), 1.0)
            small = cv2.addWeighted(small, 1.5, blur, -0.5, 0)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        gray  = clahe.apply(gray)
        if contrast != 1.0:
            lut  = np.clip((np.arange(256, dtype=np.float32) - 128)
                           * contrast + 128, 0, 255).astype(np.uint8)
            gray = lut[gray]
        idx  = (gray.astype(np.float32) / 255.0 * (N_CHARS - 1)).astype(np.int32)
        idx  = N_CHARS - 1 - idx
        return "\n".join("".join(r) for r in ASCII_LUT[idx])

# --------------------------------------------------------------------------
# Filters
# --------------------------------------------------------------------------
class FilterEngine:
    @staticmethod
    def apply(f, mode):
        if mode == "Cartoon":   return FilterEngine._cartoon(f)
        if mode == "Edge":      return FilterEngine._edge(f)
        if mode == "Cyberpunk": return FilterEngine._cyberpunk(f)
        return f

    @staticmethod
    def _cartoon(f):
        s = cv2.bilateralFilter(f, 7, 60, 60)
        g = cv2.medianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 5)
        e = cv2.adaptiveThreshold(g, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 7)
        return cv2.bitwise_and(s, cv2.cvtColor(e, cv2.COLOR_GRAY2BGR))

    @staticmethod
    def _edge(f):
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3,3), 0)
        e = cv2.Canny(g, 50, 130)
        return cv2.cvtColor(cv2.bitwise_not(e), cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _cyberpunk(f):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:,:,1] = np.clip(hsv[:,:,1]*1.7, 0, 255)
        hsv[:,:,2] = np.clip(hsv[:,:,2]*1.3, 0, 255)
        b = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        g = cv2.GaussianBlur(b, (0,0), 5)
        return cv2.addWeighted(b, 0.78, g, 0.42, 0)

# --------------------------------------------------------------------------
# Segmentation  —  mediapipe 0.10.x  FIXED
# confidence_masks[1] = person confidence map  (float, 0–1)
# --------------------------------------------------------------------------
class SegmentationEngine:

    SEG_STATUS = "disabled"   # class-level for GUI to read

    def __init__(self):
        self._ok        = False
        self._seg       = None
        self._mask      = None          # last float32 mask, shape (H,W)
        self._lock      = threading.Lock()

        if not MEDIAPIPE_OK:
            SegmentationEngine.SEG_STATUS = "mediapipe not installed"
            return

        model_ready = ensure_model()
        if not model_ready:
            SegmentationEngine.SEG_STATUS = "model download failed"
            return

        try:
            base = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
            # output_confidence_masks=True  → result.confidence_masks list
            # confidence_masks[1]           → person channel (0=bg, 1=person)
            opts = mp_vision.ImageSegmenterOptions(
                base_options=base,
                running_mode=mp_vision.RunningMode.IMAGE,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self._seg = mp_vision.ImageSegmenter.create_from_options(opts)
            self._ok  = True
            SegmentationEngine.SEG_STATUS = "ready ✓"
            print("[SEG] MediaPipe segmentation ready")
        except Exception as e:
            SegmentationEngine.SEG_STATUS = f"init error: {e}"
            print(f"[SEG] init failed: {e}")

    # called every N frames from worker thread
    def update_mask(self, frame_bgr: np.ndarray):
        if not self._ok:
            return
        try:
            rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=rgb.astype(np.uint8))
            result = self._seg.segment(mp_img)

            # confidence_masks is a list; index 1 = person class
            if result.confidence_masks and len(result.confidence_masks) > 1:
                person_conf = result.confidence_masks[1].numpy_view()
            elif result.confidence_masks and len(result.confidence_masks) == 1:
                # some model variants return only one mask (person confidence)
                person_conf = result.confidence_masks[0].numpy_view()
            else:
                return

            with self._lock:
                self._mask = person_conf.astype(np.float32).copy()
        except Exception as e:
            print(f"[SEG] mask error: {e}")

    def apply(self, frame_bgr: np.ndarray, mode: str) -> np.ndarray:
        if mode == "Full Frame":
            return frame_bgr
        if not self._ok:
            return frame_bgr

        with self._lock:
            if self._mask is None:
                return frame_bgr
            mask = self._mask.copy()

        h, w  = frame_bgr.shape[:2]
        # resize cached mask to match current frame
        mask  = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

        # threshold: pixels > 0.5 are person
        person_bool = mask > 0.5
        mask3       = np.stack([person_bool]*3, axis=-1)

        if mode == "Person Only":
            out = np.zeros_like(frame_bgr)
            out[mask3] = frame_bgr[mask3]
            return out

        if mode == "Background Removed":
            out = frame_bgr.copy()
            out[~mask3] = 0
            return out

        if mode == "Cyber Mask":
            H, W  = frame_bgr.shape[:2]
            xx    = np.linspace(0, 1, W).reshape(1, -1)
            yy    = np.linspace(0, 1, H).reshape(-1, 1)
            neon  = np.zeros((H, W, 3), dtype=np.uint8)
            neon[:,:,0] = (xx * 180 + 40).astype(np.uint8)
            neon[:,:,1] = (yy * 60).astype(np.uint8)
            neon[:,:,2] = ((1 - xx) * 200 + 40).astype(np.uint8)
            grid  = np.zeros((H, W), dtype=np.uint8)
            grid[::12,:] = 255
            grid[:,::12] = 255
            neon  = cv2.addWeighted(
                neon, 1.0, cv2.cvtColor(grid, cv2.COLOR_GRAY2BGR), 0.2, 0)
            out   = neon.copy()
            out[mask3] = frame_bgr[mask3]
            return out

        return frame_bgr

    def close(self):
        if self._ok and self._seg:
            try: self._seg.close()
            except: pass

# --------------------------------------------------------------------------
# Face tracker
# --------------------------------------------------------------------------
class FaceTracker:
    def __init__(self):
        xml       = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cc  = cv2.CascadeClassifier(xml)

    def detect(self, frame_bgr):
        s     = cv2.resize(frame_bgr, (160, 120))
        gray  = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
        faces = self._cc.detectMultiScale(gray, 1.2, 5)
        sx, sy = frame_bgr.shape[1]/160, frame_bgr.shape[0]/120
        return [(int(x*sx),int(y*sy),int(w*sx),int(h*sy)) for (x,y,w,h) in faces]

# --------------------------------------------------------------------------
# Shared state
# --------------------------------------------------------------------------
@dataclass
class Settings:
    density:       int   = 120
    contrast:      float = 1.3
    filter_mode:   str   = "Normal"
    seg_mode:      str   = "Full Frame"
    face_tracking: bool  = False
    running:       bool  = True
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self):
        with self._lock:
            return Settings(density=self.density, contrast=self.contrast,
                            filter_mode=self.filter_mode,
                            seg_mode=self.seg_mode,
                            face_tracking=self.face_tracking,
                            running=self.running)
    def update(self, **kw):
        with self._lock:
            for k, v in kw.items(): setattr(self, k, v)

@dataclass
class SharedResult:
    ascii_text:  str                  = ""
    preview_rgb: Optional[np.ndarray] = None
    fps:         float                = 0.0
    seg_active:  bool                 = False
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def set(self, txt, img, fps, seg):
        with self._lock:
            self.ascii_text=txt; self.preview_rgb=img
            self.fps=fps; self.seg_active=seg
    def get(self):
        with self._lock:
            return self.ascii_text, self.preview_rgb, self.fps, self.seg_active

# --------------------------------------------------------------------------
# Worker thread
# --------------------------------------------------------------------------
class CaptureWorker(threading.Thread):
    def __init__(self, settings, result, cam=0):
        super().__init__(daemon=True)
        self.settings = settings
        self.result   = result
        self.cam      = cam
        self._stop    = threading.Event()
        self.filters  = FilterEngine()
        self.seg      = SegmentationEngine()
        self.faces    = FaceTracker()

    def stop(self): self._stop.set()

    def run(self):
        cap = None
        for idx in [self.cam, 0, 1, 2]:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                print(f"[CAM] opened index {idx}")
                break
            cap.release()

        if not cap or not cap.isOpened():
            self.result.set("[ Camera not found ]\nCheck webcam connection.", None, 0.0, False)
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        prev_t = time.time(); fps = 0.0; frame_n = 0

        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok: time.sleep(0.01); continue

                s = self.settings.snapshot()
                if not s.running: time.sleep(0.05); continue

                frame   = cv2.flip(frame, 1)
                frame   = cv2.resize(frame, (PROC_W, PROC_H),
                                     interpolation=cv2.INTER_AREA)
                frame_n += 1

                processed = self.filters.apply(frame, s.filter_mode)

                # segmentation — throttled
                if s.seg_mode != "Full Frame" and frame_n % SEG_EVERY_N == 0:
                    self.seg.update_mask(processed)
                processed = self.seg.apply(processed, s.seg_mode)

                # face detection
                boxes = []
                if s.face_tracking and frame_n % 3 == 0:
                    boxes = self.faces.detect(processed)

                ascii_text = AsciiEngine.convert(
                    processed, cols=s.density, contrast=s.contrast)

                preview = processed.copy()
                for (x, y, w, h) in boxes:
                    cv2.rectangle(preview,(x,y),(x+w,y+h),(0,255,255),2)
                    cv2.putText(preview,"FACE",(x,max(0,y-6)),
                                cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,255),1)

                preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                now  = time.time()
                inst = 1.0 / max(now - prev_t, 1e-6)
                fps  = fps * 0.85 + inst * 0.15
                prev_t = now
                self.result.set(ascii_text, preview_rgb, fps,
                                self.seg._ok)
        finally:
            cap.release()
            self.seg.close()

# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
class AsciiStudioApp:
    DARK  = dict(bg="#0d1117", fg="#39ff14", panel="#161b22",
                 accent="#58a6ff", lbl="#8b949e")
    LIGHT = dict(bg="#ffffff", fg="#003300", panel="#f0f0f0",
                 accent="#1a73e8", lbl="#555555")

    def __init__(self, root):
        self.root     = root
        self.root.title("AI Webcam ASCII Studio  v4")
        self.root.geometry("1400x860")
        self.settings = Settings()
        self.result   = SharedResult()
        self.worker   = CaptureWorker(self.settings, self.result)
        self.theme    = self.DARK
        self._imgtk   = None
        self._prev    = ""
        self._img_mode= False
        self._img_bgr = None
        self._img_asc = ""

        self._build_ui()
        self._apply_theme()
        self.worker.start()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._refresh()

    # ── build ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.main = tk.Frame(self.root)
        self.main.pack(fill=tk.BOTH, expand=True)

        # left
        self.left = tk.Frame(self.main)
        self.left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)

        self.mode_lbl = tk.Label(self.left, text="● LIVE WEBCAM",
                                 font=("Consolas",9,"bold"), pady=3)
        self.mode_lbl.pack(fill=tk.X)

        xsc = tk.Scrollbar(self.left, orient=tk.HORIZONTAL)
        ysc = tk.Scrollbar(self.left, orient=tk.VERTICAL)
        self.txt = tk.Text(self.left, font=("Consolas",5), wrap="none",
                           bd=0, highlightthickness=0, state=tk.DISABLED,
                           cursor="arrow",
                           xscrollcommand=xsc.set, yscrollcommand=ysc.set)
        ysc.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt.pack(fill=tk.BOTH, expand=True)
        xsc.config(command=self.txt.xview)
        ysc.config(command=self.txt.yview)
        xsc.pack(fill=tk.X)

        # right
        self.right = tk.Frame(self.main, width=320)
        self.right.pack(side=tk.RIGHT, fill=tk.Y, padx=4, pady=4)
        self.right.pack_propagate(False)

        self.preview_lbl = tk.Label(self.right)
        self.preview_lbl.pack(pady=(8,2))

        self.fps_lbl = tk.Label(self.right, text="FPS: --",
                                font=("Consolas",12,"bold"))
        self.fps_lbl.pack()

        # seg status badge
        self.seg_status_lbl = tk.Label(
            self.right,
            text=f"SEG: {SegmentationEngine.SEG_STATUS}",
            font=("Consolas",7))
        self.seg_status_lbl.pack()

        # tabs
        tabs = tk.Frame(self.right)
        tabs.pack(fill=tk.X, padx=6, pady=(8,0))
        tk.Button(tabs, text="📷 Webcam", font=("Consolas",9,"bold"),
                  command=self._webcam_mode, width=12
                  ).pack(side=tk.LEFT, padx=(0,2))
        tk.Button(tabs, text="🖼 Image File", font=("Consolas",9,"bold"),
                  command=self._image_mode_fn, width=12
                  ).pack(side=tk.LEFT)

        # ── webcam controls ───────────────────────────────────────────────
        self.wc = tk.LabelFrame(self.right, text=" Webcam Controls ",
                                font=("Consolas",9,"bold"))
        self.wc.pack(fill=tk.X, padx=6, pady=6)

        self._lbl(self.wc, "ASCII Density")
        self.den_v = tk.IntVar(value=120)
        tk.Scale(self.wc, from_=40, to=200, orient=tk.HORIZONTAL,
                 variable=self.den_v,
                 command=lambda _: self.settings.update(density=self.den_v.get())
                 ).pack(fill=tk.X, padx=8)

        self._lbl(self.wc, "Contrast")
        self.con_v = tk.DoubleVar(value=1.3)
        tk.Scale(self.wc, from_=0.8, to=2.5, resolution=0.1,
                 orient=tk.HORIZONTAL, variable=self.con_v,
                 command=lambda _: self.settings.update(
                     contrast=round(self.con_v.get(),1))
                 ).pack(fill=tk.X, padx=8)

        self._lbl(self.wc, "Filter Mode")
        self.fil_v = tk.StringVar(value="Normal")
        cb = ttk.Combobox(self.wc, textvariable=self.fil_v,
                          values=FILTER_MODES, state="readonly", width=22)
        cb.pack(padx=8, pady=(0,4))
        cb.bind("<<ComboboxSelected>>",
                lambda _: self.settings.update(filter_mode=self.fil_v.get()))

        self._lbl(self.wc, "Segmentation Mode")
        self.seg_v = tk.StringVar(value="Full Frame")
        cb2 = ttk.Combobox(self.wc, textvariable=self.seg_v,
                            values=SEG_MODES, state="readonly", width=22)
        cb2.pack(padx=8, pady=(0,4))
        cb2.bind("<<ComboboxSelected>>",
                 lambda _: self._on_seg_change())

        self.seg_warn = tk.Label(self.wc, text="", font=("Consolas",7),
                                 fg="#ff6b6b", wraplength=260)
        self.seg_warn.pack(padx=8)

        self.face_v = tk.BooleanVar(value=False)
        tk.Checkbutton(self.wc, text="Face Tracking",
                       variable=self.face_v, font=("Consolas",9),
                       command=lambda: self.settings.update(
                           face_tracking=self.face_v.get())
                       ).pack(anchor="w", padx=8, pady=2)

        self.run_v = tk.BooleanVar(value=True)
        tk.Checkbutton(self.wc, text="Stream Running",
                       variable=self.run_v, font=("Consolas",9),
                       command=lambda: self.settings.update(
                           running=self.run_v.get())
                       ).pack(anchor="w", padx=8, pady=(0,4))

        # ── image controls ────────────────────────────────────────────────
        self.ic = tk.LabelFrame(self.right, text=" Image-to-ASCII ",
                                font=("Consolas",9,"bold"))

        tk.Button(self.ic, text="📂  Open Image",
                  font=("Consolas",10,"bold"),
                  command=self._open_img
                  ).pack(fill=tk.X, padx=8, pady=(8,4))

        self.img_lbl = tk.Label(self.ic, text="No image loaded",
                                font=("Consolas",7), wraplength=260)
        self.img_lbl.pack(padx=8, pady=(0,6))

        self._lbl(self.ic, "Density")
        self.id_v = tk.IntVar(value=160)
        tk.Scale(self.ic, from_=40, to=300, orient=tk.HORIZONTAL,
                 variable=self.id_v,
                 command=lambda _: self._regen()
                 ).pack(fill=tk.X, padx=8)

        self._lbl(self.ic, "Contrast")
        self.ic_v = tk.DoubleVar(value=1.4)
        tk.Scale(self.ic, from_=0.8, to=3.0, resolution=0.1,
                 orient=tk.HORIZONTAL, variable=self.ic_v,
                 command=lambda _: self._regen()
                 ).pack(fill=tk.X, padx=8)

        self._lbl(self.ic, "Filter")
        self.if_v = tk.StringVar(value="Normal")
        cb3 = ttk.Combobox(self.ic, textvariable=self.if_v,
                            values=FILTER_MODES, state="readonly", width=22)
        cb3.pack(padx=8, pady=(0,4))
        cb3.bind("<<ComboboxSelected>>", lambda _: self._regen())

        tk.Button(self.ic, text="🔄 Regenerate",
                  font=("Consolas",9), command=self._regen
                  ).pack(fill=tk.X, padx=8, pady=4)

        # bottom
        bot = tk.Frame(self.right)
        bot.pack(fill=tk.X, padx=6, side=tk.BOTTOM, pady=6)
        tk.Button(bot, text="🌓 Theme", font=("Consolas",9),
                  command=self._toggle_theme).pack(side=tk.LEFT, padx=(0,4))
        tk.Button(bot, text="💾 Save .txt", font=("Consolas",9,"bold"),
                  command=self._save).pack(side=tk.LEFT)

    def _lbl(self, p, t):
        tk.Label(p, text=t, font=("Consolas",8)
                 ).pack(anchor="w", padx=8, pady=(6,0))

    # ── segmentation change ───────────────────────────────────────────────
    def _on_seg_change(self):
        mode = self.seg_v.get()
        self.settings.update(seg_mode=mode)
        if mode != "Full Frame" and SegmentationEngine.SEG_STATUS != "ready ✓":
            self.seg_warn.configure(
                text=f"⚠ Segmentation {SegmentationEngine.SEG_STATUS}\n"
                     "See terminal for details.")
        else:
            self.seg_warn.configure(text="")

    # ── tab switching ─────────────────────────────────────────────────────
    def _webcam_mode(self):
        self._img_mode = False
        self.ic.pack_forget()
        self.wc.pack(fill=tk.X, padx=6, pady=6)
        self.fps_lbl.pack()
        self.mode_lbl.configure(text="● LIVE WEBCAM")
        self.settings.update(running=True)

    def _image_mode_fn(self):
        self._img_mode = True
        self.settings.update(running=False)
        self.wc.pack_forget()
        self.ic.pack(fill=tk.X, padx=6, pady=6)
        self.fps_lbl.pack_forget()
        self.mode_lbl.configure(text="🖼 IMAGE MODE")
        if self._img_asc:
            self._show(self._img_asc)

    # ── image to ascii ────────────────────────────────────────────────────
    def _open_img(self):
        p = filedialog.askopenfilename(
            title="Open Image",
            filetypes=[("Images","*.png *.jpg *.jpeg *.bmp *.webp *.tiff"),
                       ("All","*.*")])
        if not p: return
        img = cv2.imread(p)
        if img is None:
            messagebox.showerror("Error", f"Cannot read:\n{p}"); return
        self._img_bgr = img
        self.img_lbl.configure(text=os.path.basename(p))

        rgb   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        thumb = Image.fromarray(rgb)
        thumb.thumbnail((290, 220))
        ik = ImageTk.PhotoImage(image=thumb)
        self.preview_lbl.configure(image=ik)
        self._imgtk = ik
        self._regen()

    def _regen(self):
        if self._img_bgr is None: return
        proc = FilterEngine.apply(self._img_bgr.copy(), self.if_v.get())
        self._img_asc = AsciiEngine.convert(
            proc, cols=self.id_v.get(),
            contrast=round(self.ic_v.get(),1))
        if self._img_mode:
            self._show(self._img_asc)

    # ── display ───────────────────────────────────────────────────────────
    def _show(self, text):
        self.txt.config(state=tk.NORMAL)
        self.txt.delete("1.0", tk.END)
        self.txt.insert(tk.END, text)
        self.txt.config(state=tk.DISABLED)
        self._prev = text

    # ── theme ─────────────────────────────────────────────────────────────
    def _apply_theme(self):
        t = self.theme
        self.root.configure(bg=t["bg"])
        for w in (self.main, self.left): w.configure(bg=t["bg"])
        self.right.configure(bg=t["panel"])
        self.mode_lbl.configure(bg=t["bg"], fg=t["accent"])
        self.txt.configure(bg=t["bg"], fg=t["fg"])
        self.fps_lbl.configure(bg=t["panel"], fg=t["accent"])
        self.preview_lbl.configure(bg=t["panel"])
        self.seg_status_lbl.configure(bg=t["panel"], fg=t["lbl"])
        self.img_lbl.configure(bg=t["panel"], fg=t["lbl"])

    def _toggle_theme(self):
        self.theme = self.LIGHT if self.theme is self.DARK else self.DARK
        self._apply_theme()

    # ── save ──────────────────────────────────────────────────────────────
    def _save(self):
        text = self._img_asc if self._img_mode else self.result.get()[0]
        if not text:
            messagebox.showwarning("Empty","No ASCII to save."); return
        p = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text","*.txt")],
            initialfile="ascii_art.txt")
        if p:
            open(p,"w",encoding="utf-8").write(text)
            messagebox.showinfo("Saved", f"Saved:\n{p}")

    # ── render loop ────────────────────────────────────────────────────────
    def _refresh(self):
        if not self._img_mode:
            txt, img_rgb, fps, seg_active = self.result.get()
            if txt and txt != self._prev:
                self._show(txt)
            if img_rgb is not None:
                img   = Image.fromarray(img_rgb).resize((290, 220))
                imgtk = ImageTk.PhotoImage(image=img)
                self.preview_lbl.configure(image=imgtk)
                self._imgtk = imgtk
            self.fps_lbl.configure(text=f"FPS: {fps:.1f}")

            # Update seg status badge live
            status = SegmentationEngine.SEG_STATUS
            color  = "#39ff14" if status == "ready ✓" else "#ff6b6b"
            self.seg_status_lbl.configure(
                text=f"Segmentation: {status}", fg=color)

        self.root.after(30, self._refresh)

    def _on_close(self):
        self.settings.update(running=False)
        self.worker.stop()
        self.worker.join(timeout=2.0)
        self.root.destroy()

# --------------------------------------------------------------------------
def main():
    root = tk.Tk()
    AsciiStudioApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()