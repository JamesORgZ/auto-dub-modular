import json
import os
import shutil
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import numpy as np

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

try:
    from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk  # type: ignore
    HAS_PIL = True
except Exception:
    HAS_PIL = False

BASE_DIR = Path(__file__).resolve().parent
CONFIG_JSON_PATH = BASE_DIR / "dub_config.json"
BLUR_PRESETS_PATH = BASE_DIR / "blur_presets.json"
VIDEO_EXTS = {".mp4", ".mov", ".mkv"}

SAMPLE_BURMESE_TEXT = "ဒါက မြန်မာစာတန်း နမူနာပုံစံ ဖြစ်ပါတယ်"


def _find_ffmpeg_bins() -> tuple[str, str]:
    ff = shutil.which("ffmpeg") or "ffmpeg"
    fp = shutil.which("ffprobe") or "ffprobe"
    for cand in (
        BASE_DIR / "ffmpeg.exe",
        BASE_DIR / "bin" / "ffmpeg.exe",
        BASE_DIR / "ffmpeg" / "bin" / "ffmpeg.exe",
    ):
        if cand.exists():
            ff = str(cand)
            p_cand = cand.with_name("ffprobe.exe")
            if p_cand.exists():
                fp = str(p_cand)
            break
    return ff, fp


FFMPEG_BIN, FFPROBE_BIN = _find_ffmpeg_bins()


def list_project_videos() -> list[Path]:
    found: list[Path] = []
    for folder_name in ("input_short", "input_long", "input_videos"):
        d = BASE_DIR / folder_name
        if d.exists() and d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    found.append(p)
    return found


def probe_video_basic(video_path: Path) -> tuple[int, int, float]:
    if HAS_CV2:
        cap = cv2.VideoCapture(str(video_path))
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            n = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            if w > 0 and h > 0 and n > 0:
                return w, h, max(1.0, n / max(1.0, fps))
        finally:
            cap.release()

    raw = subprocess.check_output(
        [
            FFPROBE_BIN,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height",
            "-of",
            "json",
            str(video_path),
        ],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    data = json.loads(raw)
    dur = float((data.get("format") or {}).get("duration") or 60.0)
    w, h = 1920, 1080
    for st in data.get("streams") or []:
        if st.get("codec_type") == "video" and st.get("width") and st.get("height"):
            w, h = int(st["width"]), int(st["height"])
            break
    return w, h, max(1.0, dur)


def read_frame_rgb(video_path: Path, time_sec: float, w: int, h: int) -> Optional[np.ndarray]:
    t = max(0.0, float(time_sec))
    if HAS_CV2:
        cap = cv2.VideoCapture(str(video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    try:
        res = subprocess.run(
            [
                FFMPEG_BIN,
                "-v",
                "error",
                "-ss",
                f"{t:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        expected = w * h * 3
        if res.returncode == 0 and len(res.stdout) >= expected:
            return np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape(h, w, 3).copy()
    except Exception:
        pass
    return None


def _box_blur_np(patch: np.ndarray, radius: int) -> np.ndarray:
    """Fast 2-pass box blur on an RGB uint8 patch (uses cv2 if available, else pure numpy)."""
    r = max(1, int(radius))
    if HAS_CV2:
        k = max(3, (r * 2) | 1)
        out = cv2.blur(patch, (k, k))
        out = cv2.blur(out, (k, k))
        return out

    arr = patch.astype(np.float32)
    h, w, _ = arr.shape
    rx = min(r, max(1, w // 3))
    ry = min(r, max(1, h // 3))
    for _ in range(2):
        # Horizontal pass via cumulative sum
        pad_x = np.pad(arr, ((0, 0), (rx, rx), (0, 0)), mode="edge")
        cs_x = np.cumsum(pad_x, axis=1)
        cs_x = np.pad(cs_x, ((0, 0), (1, 0), (0, 0)), mode="constant")
        arr = (cs_x[:, 2 * rx + 1 :, :] - cs_x[:, : -(2 * rx + 1), :]) / float(2 * rx + 1)
        # Vertical pass via cumulative sum
        pad_y = np.pad(arr, ((ry, ry), (0, 0), (0, 0)), mode="edge")
        cs_y = np.cumsum(pad_y, axis=0)
        cs_y = np.pad(cs_y, ((1, 0), (0, 0), (0, 0)), mode="constant")
        arr = (cs_y[2 * ry + 1 :, :, :] - cs_y[: -(2 * ry + 1), :, :]) / float(2 * ry + 1)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _feathered_alpha_2d(bw: int, bh: int) -> np.ndarray:
    fx = max(6, min(26, int(round(bw * 0.045))))
    fy = max(5, min(16, int(round(bh * 0.16))))
    x_env = np.ones(bw, dtype=np.float32)
    if fx * 2 < bw:
        rx = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fx, dtype=np.float32)))
        x_env[:fx] = rx
        x_env[-fx:] = rx[::-1]
    y_env = np.ones(bh, dtype=np.float32)
    if fy * 2 < bh:
        ry = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fy, dtype=np.float32)))
        y_env[:fy] = ry
        y_env[-fy:] = ry[::-1]
    return np.outer(y_env, x_env)[:, :, None]


def render_blur_preview_rgb(
    frame_rgb: np.ndarray,
    box_norm: tuple[float, float, float, float],
    mode: str,
    style: str,
    strength: int,
    tint: float,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Applies the exact selected blur style onto an RGB frame for WYSIWYG live preview."""
    h, w, _ = frame_rgb.shape
    xf, yf, wf, hf = box_norm
    bx = max(0, min(w - 16, int(round(xf * w))))
    by = max(0, min(h - 16, int(round(yf * h))))
    bw = max(16, min(w - bx, int(round(wf * w))))
    bh = max(16, min(h - by, int(round(hf * h))))

    out = frame_rgb.copy()
    if mode == "off":
        return out, (bx, by, bw, bh)

    if style == "delogo":
        # Preview approximation of FFmpeg delogo (bilinear interpolation from 4 borders)
        y1 = max(0, by - 1)
        y2 = min(h - 1, by + bh)
        x1 = max(0, bx - 1)
        x2 = min(w - 1, bx + bw)
        top_row = frame_rgb[y1 : y1 + 1, bx : bx + bw, :].astype(np.float32)
        bot_row = frame_rgb[y2 : y2 + 1, bx : bx + bw, :].astype(np.float32)
        left_col = frame_rgb[by : by + bh, x1 : x1 + 1, :].astype(np.float32)
        right_col = frame_rgb[by : by + bh, x2 : x2 + 1, :].astype(np.float32)
        ty = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None, None]
        tx = np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :, None]
        v_interp = top_row * (1.0 - ty) + bot_row * ty
        h_interp = left_col * (1.0 - tx) + right_col * tx
        blended = _box_blur_np(np.clip(0.6 * v_interp + 0.4 * h_interp, 0, 255).astype(np.uint8), 3)
        out[by : by + bh, bx : bx + bw] = blended
        return out, (bx, by, bw, bh)

    # Scale strength proportionally to preview frame size vs 1080p
    scale_k = min(w, h) / 1080.0
    eff_r = max(2, int(round(strength * max(0.35, scale_k))))
    patch = out[by : by + bh, bx : bx + bw]
    blurred = _box_blur_np(patch, eff_r).astype(np.float32)

    if style == "frosted" and tint > 0.01:
        blurred *= max(0.35, min(1.0, 1.0 - tint))

    if style in ("frosted", "feathered"):
        alpha = _feathered_alpha_2d(bw, bh)
        comp = patch.astype(np.float32) * (1.0 - alpha) + blurred * alpha
        out[by : by + bh, bx : bx + bw] = np.clip(comp, 0, 255).astype(np.uint8)
    else:
        out[by : by + bh, bx : bx + bw] = np.clip(blurred, 0, 255).astype(np.uint8)

    return out, (bx, by, bw, bh)


def auto_detect_box_norm(video_path: Path, w: int, h: int, dur: float) -> Optional[list[float]]:
    """Fast auto-detect of Chinese hardsub band (same detector used in dub_all.py)."""
    rw = 480
    rh = max(40, int(round(h * (rw / float(w)) / 2.0)) * 2)
    s_t = min(2.0, dur * 0.05)
    e_t = max(s_t + 0.5, dur - min(2.0, dur * 0.05))
    times = [float(x) for x in np.linspace(s_t, e_t, 18)]

    frames = []
    if HAS_CV2:
        cap = cv2.VideoCapture(str(video_path))
        try:
            for t in times:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    sm = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
                    gray = (0.299 * sm[:, :, 2] + 0.587 * sm[:, :, 1] + 0.114 * sm[:, :, 0]).astype(np.float32)
                    frames.append(gray)
        finally:
            cap.release()
    else:
        expected = rw * rh
        for t in times:
            try:
                res = subprocess.run(
                    [
                        FFMPEG_BIN, "-v", "error", "-ss", f"{t:.3f}", "-i", str(video_path),
                        "-frames:v", "1", "-vf", f"scale={rw}:{rh}:flags=bilinear,format=gray",
                        "-f", "rawvideo", "pipe:1",
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=8,
                )
                if res.returncode == 0 and len(res.stdout) >= expected:
                    frames.append(np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape(rh, rw).astype(np.float32))
            except Exception:
                pass

    if len(frames) < 4:
        return None

    arr = np.stack(frames, axis=0)
    dx = np.abs(np.diff(arr, axis=2))
    bright = arr[:, :, :-1] > 180.0
    bd = bright.copy()
    for sh in (1, 2):
        bd[:, :, sh:] |= bright[:, :, :-sh]
        bd[:, :, :-sh] |= bright[:, :, sh:]
    tm = (dx > 40.0) & bd

    x0, x1 = int(rw * 0.18), int(rw * 0.82)
    y0, y1 = int(rh * 0.52), int(rh * 0.96)
    row_score = np.percentile(np.mean(tm[:, :, x0:x1], axis=2), 80, axis=0)
    row_score[:y0] = 0.0
    row_score[y1:] = 0.0
    peak = float(np.max(row_score)) if row_score.size else 0.0
    if peak < 0.055:
        return None

    peak_y = int(np.argmax(row_score))
    max_gap = max(2, int(rh * 0.025))
    top_y = peak_y
    gap = 0
    for r in range(peak_y - 1, y0 - 1, -1):
        if row_score[r] >= max(0.025, peak * 0.28):
            top_y, gap = r, 0
        else:
            gap += 1
            if gap > max_gap:
                break
    bot_y = peak_y
    gap = 0
    for r in range(peak_y + 1, y1):
        if row_score[r] >= max(0.025, peak * 0.28):
            bot_y, gap = r, 0
        else:
            gap += 1
            if gap > max_gap:
                break

    yt = max(0.45, top_y / float(rh) - 0.008)
    yb = min(0.99, (bot_y + 1) / float(rh) + 0.008)
    if (yb - yt) < 0.048:
        mid = 0.5 * (yt + yb)
        yt, yb = max(0.45, mid - 0.024), min(0.99, mid + 0.024)
    elif (yb - yt) > 0.13:
        mid = peak_y / float(rh)
        yt, yb = max(0.45, mid - 0.065), min(0.99, mid + 0.065)

    band = tm[:, top_y : bot_y + 1, :]
    col_score = np.percentile(np.mean(band, axis=1), 90, axis=0)
    col_score[: int(rw * 0.08)] = 0.0
    col_score[int(rw * 0.92) :] = 0.0
    c_peak = float(np.max(col_score)) if col_score.size else 0.0
    act_x = np.flatnonzero(col_score >= max(0.028, c_peak * 0.24))
    is_land = w > h
    min_hw = 0.28 if is_land else 0.35
    max_hw = 0.36 if is_land else 0.42
    if act_x.size > 0:
        xl = max(0.08, act_x[0] / float(rw) - 0.03)
        xr = min(0.92, (act_x[-1] + 1) / float(rw) + 0.03)
        hw_val = min(max_hw, max(0.50 - xl, xr - 0.50, min_hw))
    else:
        hw_val = min_hw
    xl_f = max(0.08, 0.50 - hw_val)
    xr_f = min(0.92, 0.50 + hw_val)
    return [round(xl_f, 4), round(yt, 4), round(xr_f - xl_f, 4), round(yb - yt, 4)]


def load_json_safe(path: Path) -> dict:
    if path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}


def save_json_safe(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fmt_time(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    return f"{h}:{m:02d}:{ss:02d}" if h else f"{m:02d}:{ss:02d}"


def _find_myanmar_ttf() -> Optional[str]:
    candidates = [
        BASE_DIR / "fonts" / "Pyidaungsu-2.5.3_Bold.ttf",
        BASE_DIR / "fonts" / "Pyidaungsu-Bold.ttf",
        BASE_DIR / "fonts" / "Pyidaungsu.ttf",
        Path("C:/Windows/Fonts/Pyidaungsu-Bold.ttf"),
        Path("C:/Windows/Fonts/Pyidaungsu.ttf"),
        Path("C:/Windows/Fonts/mmrtextb.ttf"),
        Path("C:/Windows/Fonts/mmrtext.ttf"),
    ]
    if (BASE_DIR / "fonts").exists():
        for p in sorted((BASE_DIR / "fonts").glob("*.ttf")):
            candidates.insert(0, p)
    for c in candidates:
        if c.exists():
            return str(c)
    return None


class BlurTunerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Myanmar AI Dubbing — Visual Blur & Subtitle Tuner")
        self.root.geometry("1260x760")
        self.root.minsize(1020, 640)

        self.videos: list[Path] = list_project_videos()
        self.current_video: Optional[Path] = None
        self.vid_w = 1920
        self.vid_h = 1080
        self.vid_dur = 60.0
        self.cur_time = 10.0
        self.raw_frame: Optional[np.ndarray] = None
        self.disp_w = 800
        self.disp_h = 450
        self.photo_ref = None
        self.drag_start: Optional[tuple[int, int]] = None
        self.my_font_path = _find_myanmar_ttf()

        cfg = load_json_safe(CONFIG_JSON_PATH)
        mbox = cfg.get("chinese_sub_blur_manual_box", [0.15, 0.835, 0.70, 0.072])
        if not (isinstance(mbox, list) and len(mbox) == 4):
            mbox = [0.15, 0.835, 0.70, 0.072]

        self.var_mode = tk.StringVar(value=str(cfg.get("chinese_sub_blur_mode", "manual")))
        self.var_style = tk.StringVar(value=str(cfg.get("chinese_sub_blur_style", "frosted")))
        self.var_dynamic = tk.BooleanVar(value=bool(cfg.get("chinese_sub_blur_dynamic", True)))
        self.var_align_sub = tk.BooleanVar(value=bool(cfg.get("chinese_sub_blur_align_my_sub", True)))
        self.var_show_box = tk.BooleanVar(value=True)
        self.var_show_sub = tk.BooleanVar(value=True)

        self.var_x = tk.DoubleVar(value=round(float(mbox[0]) * 100.0, 2))
        self.var_y = tk.DoubleVar(value=round(float(mbox[1]) * 100.0, 2))
        self.var_w = tk.DoubleVar(value=round(float(mbox[2]) * 100.0, 2))
        self.var_h = tk.DoubleVar(value=round(float(mbox[3]) * 100.0, 2))
        self.var_strength = tk.IntVar(value=int(cfg.get("chinese_sub_blur_strength", 14)))
        self.var_tint = tk.IntVar(value=int(round(float(cfg.get("chinese_sub_blur_tint", 0.25)) * 100)))
        self.var_font_size = tk.IntVar(value=int(cfg.get("subtitle_font_size_landscape", 76)))
        self.var_sub_offset = tk.IntVar(value=int(cfg.get("subtitle_margin_v_offset", 0)))
        self.var_time = tk.DoubleVar(value=10.0)
        self.var_status = tk.StringVar(value="ဗီဒီယိုတစ်ခုရွေးပြီး ပုံပေါ် Mouse နဲ့ ဆွဲ (သို့) Slider များနဲ့ ချိန်ပါ")

        self._build_ui()

        if self.videos:
            self.combo_video.current(0)
            self._load_video(self.videos[0])

    def _build_ui(self) -> None:
        # Top toolbar
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill=tk.X)

        ttk.Label(top, text="Video:").pack(side=tk.LEFT, padx=(0, 6))
        self.combo_video = ttk.Combobox(
            top,
            values=[f"{p.parent.name}/{p.name}" for p in self.videos],
            width=55,
            state="readonly",
        )
        self.combo_video.pack(side=tk.LEFT, padx=(0, 6))
        self.combo_video.bind("<<ComboboxSelected>>", self._on_video_selected)

        ttk.Button(top, text="Browse...", command=self._browse_video).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Auto-Detect Blur", command=self._run_auto_detect).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Save Preview PNG", command=self._save_preview_png).pack(side=tk.LEFT, padx=4)

        # Main split area
        main = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        main.pack(fill=tk.BOTH, expand=True)

        # Left: Canvas + Timeline
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(left, bg="#181818", cursor="crosshair", highlightthickness=1)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
        self.canvas.bind("<Configure>", lambda _e: self._redraw_preview())

        tl = ttk.Frame(left, padding=(0, 6, 0, 0))
        tl.pack(fill=tk.X)
        ttk.Button(tl, text="-10s", width=5, command=lambda: self._jump_time(-10)).pack(side=tk.LEFT, padx=2)
        ttk.Button(tl, text="-2s", width=4, command=lambda: self._jump_time(-2)).pack(side=tk.LEFT, padx=2)
        self.scale_time = ttk.Scale(tl, from_=0.0, to=60.0, variable=self.var_time, command=self._on_time_slide)
        self.scale_time.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.lbl_time = ttk.Label(tl, text="00:10 / 01:00", width=16)
        self.lbl_time.pack(side=tk.LEFT, padx=4)
        ttk.Button(tl, text="+2s", width=4, command=lambda: self._jump_time(2)).pack(side=tk.LEFT, padx=2)
        ttk.Button(tl, text="+10s", width=5, command=lambda: self._jump_time(10)).pack(side=tk.LEFT, padx=2)

        # Right: Controls panel
        right = ttk.Frame(main, width=340, padding=(12, 0, 0, 0))
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        # Mode & Style
        grp_style = ttk.LabelFrame(right, text="Blur Mode & Style", padding=8)
        grp_style.pack(fill=tk.X, pady=(0, 8))

        r1 = ttk.Frame(grp_style)
        r1.pack(fill=tk.X, pady=2)
        ttk.Label(r1, text="Mode:", width=9).pack(side=tk.LEFT)
        cb_mode = ttk.Combobox(r1, textvariable=self.var_mode, values=["manual", "auto", "off"], state="readonly", width=18)
        cb_mode.pack(side=tk.LEFT, fill=tk.X, expand=True)
        cb_mode.bind("<<ComboboxSelected>>", lambda _e: self._redraw_preview())

        r2 = ttk.Frame(grp_style)
        r2.pack(fill=tk.X, pady=2)
        ttk.Label(r2, text="Style:", width=9).pack(side=tk.LEFT)
        cb_style = ttk.Combobox(r2, textvariable=self.var_style, values=["frosted", "feathered", "box", "delogo"], state="readonly", width=18)
        cb_style.pack(side=tk.LEFT, fill=tk.X, expand=True)
        cb_style.bind("<<ComboboxSelected>>", lambda _e: self._redraw_preview())

        ttk.Checkbutton(
            grp_style,
            text="Dynamic Blur (စကားပြောချိန်မှာပဲ Blur ပေါ်မယ်)",
            variable=self.var_dynamic,
        ).pack(anchor=tk.W, pady=(4, 0))
        ttk.Checkbutton(
            grp_style,
            text="Show Dashed Box Guide",
            variable=self.var_show_box,
            command=self._redraw_preview,
        ).pack(anchor=tk.W)
        ttk.Checkbutton(
            grp_style,
            text="Preview Burmese Subtitle",
            variable=self.var_show_sub,
            command=self._redraw_preview,
        ).pack(anchor=tk.W)

        # Geometry sliders
        grp_box = ttk.LabelFrame(right, text="Blur Box & Strength (Mouse ဆွဲပြီးလည်း ချိန်နိုင်)", padding=8)
        grp_box.pack(fill=tk.X, pady=(0, 8))

        self._add_slider(grp_box, "X (%)", self.var_x, 0.0, 90.0, "{:.1f}%")
        self._add_slider(grp_box, "Y (%)", self.var_y, 35.0, 96.0, "{:.1f}%")
        self._add_slider(grp_box, "Width (%)", self.var_w, 8.0, 98.0, "{:.1f}%")
        self._add_slider(grp_box, "Height (%)", self.var_h, 2.5, 25.0, "{:.1f}%")
        self._add_slider(grp_box, "Strength", self.var_strength, 4, 30, "{:.0f}")
        self._add_slider(grp_box, "Dark Tint", self.var_tint, 0, 60, "{:.0f}%")

        # Subtitle controls
        grp_sub = ttk.LabelFrame(right, text="Burmese Subtitle Alignment", padding=8)
        grp_sub.pack(fill=tk.X, pady=(0, 8))

        ttk.Checkbutton(
            grp_sub,
            text="Auto-Align on Blur Box",
            variable=self.var_align_sub,
            command=self._redraw_preview,
        ).pack(anchor=tk.W)
        self._add_slider(grp_sub, "Font Size", self.var_font_size, 36, 120, "{:.0f}px")
        self._add_slider(grp_sub, "Y Offset", self.var_sub_offset, -80, 80, "{:+.0f}px")

        # Save buttons
        grp_save = ttk.LabelFrame(right, text="Save Settings", padding=8)
        grp_save.pack(fill=tk.X, pady=(0, 6))

        ttk.Button(
            grp_save,
            text="Save Global -> dub_config.json (Project တစ်ခုလုံး)",
            command=self._save_global,
        ).pack(fill=tk.X, pady=3)
        ttk.Button(
            grp_save,
            text="Save This Video Only -> blur_presets.json",
            command=self._save_per_video,
        ).pack(fill=tk.X, pady=3)
        ttk.Button(
            grp_save,
            text="Remove This Video Override (Use Global)",
            command=self._clear_per_video,
        ).pack(fill=tk.X, pady=3)

        # Status bar
        status = ttk.Label(self.root, textvariable=self.var_status, relief=tk.SUNKEN, anchor=tk.W, padding=4)
        status.pack(fill=tk.X, side=tk.BOTTOM)

    def _add_slider(self, parent, label: str, var, lo: float, hi: float, fmt: str) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, width=9).pack(side=tk.LEFT)
        val_lbl = ttk.Label(row, text=fmt.format(float(var.get())), width=7, anchor=tk.E)

        def _on_chg(_v=None):
            val_lbl.config(text=fmt.format(float(var.get())))
            self._redraw_preview()

        sc = ttk.Scale(row, from_=lo, to=hi, variable=var, command=_on_chg)
        sc.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        val_lbl.pack(side=tk.RIGHT)
        var._lbl = val_lbl
        var._fmt = fmt

    def _refresh_slider_labels(self) -> None:
        for v in (self.var_x, self.var_y, self.var_w, self.var_h, self.var_strength, self.var_tint, self.var_font_size, self.var_sub_offset):
            if hasattr(v, "_lbl"):
                v._lbl.config(text=v._fmt.format(float(v.get())))

    def _on_video_selected(self, _evt=None) -> None:
        idx = self.combo_video.current()
        if 0 <= idx < len(self.videos):
            self._load_video(self.videos[idx])

    def _browse_video(self) -> None:
        p = filedialog.askopenfilename(
            title="Select Video",
            initialdir=str(BASE_DIR),
            filetypes=[("Videos", "*.mp4 *.mkv *.mov"), ("All files", "*.*")],
        )
        if p:
            vp = Path(p)
            if vp not in self.videos:
                self.videos.append(vp)
                self.combo_video["values"] = [f"{x.parent.name}/{x.name}" for x in self.videos]
            self.combo_video.current(self.videos.index(vp))
            self._load_video(vp)

    def _load_video(self, video_path: Path) -> None:
        self.current_video = video_path
        try:
            self.vid_w, self.vid_h, self.vid_dur = probe_video_basic(video_path)
        except Exception as e:
            messagebox.showerror("Error", f"Could not open video:\n{e}")
            return

        # Load per-video preset if exists, else global config
        presets = load_json_safe(BLUR_PRESETS_PATH)
        ov = presets.get(video_path.name) or presets.get(video_path.stem)
        cfg = load_json_safe(CONFIG_JSON_PATH)
        is_land = self.vid_w > self.vid_h
        default_fs = int(cfg.get("subtitle_font_size_landscape" if is_land else "subtitle_font_size_portrait", 76 if is_land else 88))

        if isinstance(ov, dict):
            self.var_mode.set(str(ov.get("mode", "manual")))
            self.var_style.set(str(ov.get("style", cfg.get("chinese_sub_blur_style", "frosted"))))
            self.var_strength.set(int(ov.get("strength", cfg.get("chinese_sub_blur_strength", 14))))
            self.var_tint.set(int(round(float(ov.get("tint", cfg.get("chinese_sub_blur_tint", 0.25))) * 100)))
            self.var_dynamic.set(bool(ov.get("dynamic", cfg.get("chinese_sub_blur_dynamic", True))))
            self.var_align_sub.set(bool(ov.get("align_my_sub", True)))
            self.var_sub_offset.set(int(ov.get("margin_v_offset", 0)))
            self.var_font_size.set(int(ov.get("font_size", default_fs)))
            mb = ov.get("manual_box")
            if isinstance(mb, list) and len(mb) == 4:
                self.var_x.set(round(float(mb[0]) * 100.0, 2))
                self.var_y.set(round(float(mb[1]) * 100.0, 2))
                self.var_w.set(round(float(mb[2]) * 100.0, 2))
                self.var_h.set(round(float(mb[3]) * 100.0, 2))
            src_note = "Per-Video Override Loaded"
        else:
            self.var_font_size.set(default_fs)
            src_note = "Global Config Loaded"

        self._refresh_slider_labels()
        self.scale_time.config(from_=0.0, to=max(1.0, self.vid_dur - 0.5))
        init_t = min(max(3.0, self.vid_dur * 0.08), max(0.5, self.vid_dur - 1.0))
        self.var_time.set(init_t)
        self._seek_frame(init_t)
        self.var_status.set(f"{video_path.name} ({self.vid_w}x{self.vid_h}, {_fmt_time(self.vid_dur)}) | {src_note}")

    def _on_time_slide(self, _val=None) -> None:
        self._seek_frame(float(self.var_time.get()))

    def _jump_time(self, delta: float) -> None:
        t = max(0.0, min(max(0.0, self.vid_dur - 0.5), float(self.var_time.get()) + delta))
        self.var_time.set(t)
        self._seek_frame(t)

    def _seek_frame(self, t: float) -> None:
        if self.current_video is None:
            return
        self.cur_time = t
        self.lbl_time.config(text=f"{_fmt_time(t)} / {_fmt_time(self.vid_dur)}")
        frame = read_frame_rgb(self.current_video, t, self.vid_w, self.vid_h)
        if frame is not None:
            self.raw_frame = frame
            self._redraw_preview()

    def _run_auto_detect(self) -> None:
        if self.current_video is None:
            return
        self.var_status.set("တရုတ်စာတန်းနေရာ Auto-Detect ရှာနေပါသည်...")
        self.root.update_idletasks()
        box = auto_detect_box_norm(self.current_video, self.vid_w, self.vid_h, self.vid_dur)
        if box is None:
            self.var_status.set("Auto-Detect မတွေ့ပါ — Mouse နဲ့ တိုက်ရိုက်ဆွဲသတ်မှတ်နိုင်ပါသည်")
            return
        self.var_mode.set("manual")
        self.var_x.set(round(box[0] * 100.0, 2))
        self.var_y.set(round(box[1] * 100.0, 2))
        self.var_w.set(round(box[2] * 100.0, 2))
        self.var_h.set(round(box[3] * 100.0, 2))
        self._refresh_slider_labels()
        self._redraw_preview()
        self.var_status.set(f"Auto-Detected Box: x={box[0]*100:.1f}%, y={box[1]*100:.1f}%, w={box[2]*100:.1f}%, h={box[3]*100:.1f}%")

    def _get_box_norm(self) -> tuple[float, float, float, float]:
        xf = max(0.0, min(0.95, float(self.var_x.get()) / 100.0))
        yf = max(0.0, min(0.96, float(self.var_y.get()) / 100.0))
        wf = max(0.04, min(1.0 - xf, float(self.var_w.get()) / 100.0))
        hf = max(0.02, min(1.0 - yf, float(self.var_h.get()) / 100.0))
        return xf, yf, wf, hf

    def _redraw_preview(self) -> None:
        if self.raw_frame is None:
            return
        cw = max(200, self.canvas.winfo_width())
        ch = max(200, self.canvas.winfo_height())
        fh, fw, _ = self.raw_frame.shape
        scale = min(cw / float(fw), ch / float(fh))
        dw = max(64, int(round(fw * scale)))
        dh = max(64, int(round(fh * scale)))
        self.disp_w, self.disp_h = dw, dh
        self.ox = (cw - dw) // 2
        self.oy = (ch - dh) // 2

        if HAS_CV2:
            small = cv2.resize(self.raw_frame, (dw, dh), interpolation=cv2.INTER_AREA)
        elif HAS_PIL:
            small = np.array(Image.fromarray(self.raw_frame).resize((dw, dh), Image.BILINEAR))
        else:
            ys = np.linspace(0, fh - 1, dh).astype(int)
            xs = np.linspace(0, fw - 1, dw).astype(int)
            small = self.raw_frame[ys][:, xs]

        box_norm = self._get_box_norm()
        preview_rgb, (bx, by, bw, bh) = render_blur_preview_rgb(
            small,
            box_norm,
            mode=self.var_mode.get(),
            style=self.var_style.get(),
            strength=int(self.var_strength.get()),
            tint=float(self.var_tint.get()) / 100.0,
        )

        # Draw Burmese subtitle preview via PIL if available
        if self.var_show_sub.get() and HAS_PIL:
            pil_img = Image.fromarray(preview_rgb)
            draw = ImageDraw.Draw(pil_img)
            # Match 1080p playres scaling
            play_h = 1080 if fw > fh else 1920
            fs_1080 = int(self.var_font_size.get())
            fs_disp = max(12, int(round(fs_1080 * (dh / float(play_h)))))
            try:
                font = ImageFont.truetype(self.my_font_path, fs_disp) if self.my_font_path else ImageFont.load_default()
            except Exception:
                font = ImageFont.load_default()

            offset_disp = int(round(int(self.var_sub_offset.get()) * (dh / float(play_h))))
            if self.var_align_sub.get() and self.var_mode.get() != "off":
                mid_y = by + 0.5 * bh - offset_disp
            else:
                base_mv = 95 if fw > fh else 360
                mid_y = dh - int(round((base_mv + int(self.var_sub_offset.get())) * (dh / float(play_h)))) - fs_disp * 0.5

            bbox = draw.textbbox((0, 0), SAMPLE_BURMESE_TEXT, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            tx = (dw - tw) // 2
            ty = max(4, min(dh - th - 4, int(round(mid_y - th * 0.5))))
            for dx_o, dy_o in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1)):
                draw.text((tx + dx_o, ty + dy_o), SAMPLE_BURMESE_TEXT, font=font, fill=(0, 230, 255))
            draw.text((tx, ty), SAMPLE_BURMESE_TEXT, font=font, fill=(255, 255, 255))
            preview_rgb = np.array(pil_img)

        if HAS_PIL:
            self.photo_ref = ImageTk.PhotoImage(Image.fromarray(preview_rgb))
        else:
            ppm = f"P6\n{dw} {dh}\n255\n".encode("ascii") + preview_rgb.tobytes()
            self.photo_ref = tk.PhotoImage(data=ppm, format="PPM")

        self.canvas.delete("all")
        self.canvas.create_image(self.ox, self.oy, anchor=tk.NW, image=self.photo_ref)

        if self.var_show_box.get() and self.var_mode.get() != "off":
            self.canvas.create_rectangle(
                self.ox + bx,
                self.oy + by,
                self.ox + bx + bw,
                self.oy + by + bh,
                outline="#FFE600",
                width=2,
                dash=(6, 4),
            )

    def _on_mouse_down(self, evt) -> None:
        if self.raw_frame is None:
            return
        self.drag_start = (evt.x, evt.y)

    def _on_mouse_drag(self, evt) -> None:
        if self.drag_start is None or self.raw_frame is None:
            return
        x0, y0 = self.drag_start
        x1, y1 = evt.x, evt.y
        if abs(x1 - x0) < 12 or abs(y1 - y0) < 8:
            return
        lx = max(0, min(self.disp_w - 4, min(x0, x1) - self.ox))
        rx = max(lx + 8, min(self.disp_w, max(x0, x1) - self.ox))
        ty = max(0, min(self.disp_h - 4, min(y0, y1) - self.oy))
        by = max(ty + 8, min(self.disp_h, max(y0, y1) - self.oy))

        self.var_mode.set("manual")
        self.var_x.set(round(100.0 * lx / float(self.disp_w), 2))
        self.var_y.set(round(100.0 * ty / float(self.disp_h), 2))
        self.var_w.set(round(100.0 * (rx - lx) / float(self.disp_w), 2))
        self.var_h.set(round(100.0 * (by - ty) / float(self.disp_h), 2))
        self._refresh_slider_labels()
        self._redraw_preview()

    def _on_mouse_up(self, _evt) -> None:
        self.drag_start = None

    def _save_global(self) -> None:
        cfg = load_json_safe(CONFIG_JSON_PATH)
        xf, yf, wf, hf = self._get_box_norm()
        cfg["chinese_sub_blur_mode"] = self.var_mode.get()
        cfg["chinese_sub_blur_style"] = self.var_style.get()
        cfg["chinese_sub_blur_strength"] = int(self.var_strength.get())
        cfg["chinese_sub_blur_tint"] = round(float(self.var_tint.get()) / 100.0, 2)
        cfg["chinese_sub_blur_dynamic"] = bool(self.var_dynamic.get())
        cfg["chinese_sub_blur_align_my_sub"] = bool(self.var_align_sub.get())
        cfg["chinese_sub_blur_manual_box"] = [round(xf, 4), round(yf, 4), round(wf, 4), round(hf, 4)]
        cfg["subtitle_margin_v_offset"] = int(self.var_sub_offset.get())
        if self.vid_w > self.vid_h:
            cfg["subtitle_font_size_landscape"] = int(self.var_font_size.get())
        else:
            cfg["subtitle_font_size_portrait"] = int(self.var_font_size.get())
        save_json_safe(CONFIG_JSON_PATH, cfg)
        self.var_status.set("Saved Global Blur Settings -> dub_config.json (Project တစ်ခုလုံးအတွက် သိမ်းပြီးပါပြီ!)")
        messagebox.showinfo("Saved Global", "Project တစ်ခုလုံးအတွက် Blur Setting ကို dub_config.json ထဲ သိမ်းပြီးပါပြီ!")

    def _save_per_video(self) -> None:
        if self.current_video is None:
            messagebox.showwarning("No Video", "အရင်ဆုံး ဗီဒီယိုတစ်ခု ရွေးပါ။")
            return
        presets = load_json_safe(BLUR_PRESETS_PATH)
        xf, yf, wf, hf = self._get_box_norm()
        presets[self.current_video.name] = {
            "mode": self.var_mode.get(),
            "style": self.var_style.get(),
            "strength": int(self.var_strength.get()),
            "tint": round(float(self.var_tint.get()) / 100.0, 2),
            "dynamic": bool(self.var_dynamic.get()),
            "align_my_sub": bool(self.var_align_sub.get()),
            "manual_box": [round(xf, 4), round(yf, 4), round(wf, 4), round(hf, 4)],
            "margin_v_offset": int(self.var_sub_offset.get()),
            "font_size": int(self.var_font_size.get()),
        }
        save_json_safe(BLUR_PRESETS_PATH, presets)
        self.var_status.set(f"Saved Per-Video Override -> blur_presets.json ({self.current_video.name})")
        messagebox.showinfo(
            "Saved Per-Video",
            f"'{self.current_video.name}' အတွက် သီးသန့် Blur Setting ကို blur_presets.json ထဲ သိမ်းပြီးပါပြီ!",
        )

    def _clear_per_video(self) -> None:
        if self.current_video is None:
            return
        presets = load_json_safe(BLUR_PRESETS_PATH)
        removed = False
        for k in (self.current_video.name, self.current_video.stem):
            if k in presets:
                del presets[k]
                removed = True
        if removed:
            save_json_safe(BLUR_PRESETS_PATH, presets)
            self.var_status.set(f"Removed per-video override for {self.current_video.name}")
            messagebox.showinfo("Removed", "ဒီဗီဒီယိုရဲ့ သီးသန့် Override ကို ဖျက်လိုက်ပါပြီ (Global Config ပြန်သုံးပါမယ်)။")
        else:
            self.var_status.set("No per-video override found for this video.")

    def _save_preview_png(self) -> None:
        if self.raw_frame is None or self.current_video is None:
            return
        out_png = BASE_DIR / f"{self.current_video.stem}_blur_preview.png"
        full_rgb, _ = render_blur_preview_rgb(
            self.raw_frame,
            self._get_box_norm(),
            mode=self.var_mode.get(),
            style=self.var_style.get(),
            strength=int(self.var_strength.get()),
            tint=float(self.var_tint.get()) / 100.0,
        )
        if HAS_PIL:
            Image.fromarray(full_rgb).save(str(out_png))
        elif HAS_CV2:
            cv2.imwrite(str(out_png), cv2.cvtColor(full_rgb, cv2.COLOR_RGB2BGR))
        else:
            out_png = out_png.with_suffix(".ppm")
            h, w, _ = full_rgb.shape
            out_png.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + full_rgb.tobytes())
        self.var_status.set(f"Saved 1:1 full preview -> {out_png.name}")


def main() -> None:
    root = tk.Tk()
    BlurTunerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
