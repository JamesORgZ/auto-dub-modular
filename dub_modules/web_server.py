"""
Local Web Studio Backend for Myanmar AI Auto-Dubbing (Zero Extra Dependencies)
------------------------------------------------------------------------------
Runs on http://127.0.0.1:7860 using Python's built-in ThreadingHTTPServer.
Provides full control over:
  - Visual Interactive Blur & Burmese Subtitle Tuner (with real video frames + Auto-Detect)
  - All dub_config.json settings (BGM/Dub volume, FPS, HEVC CQ, GPU Server, ASR/Diarizer, Gemini Fresh Guest, etc.)
  - Video Queue (input_short / input_long / input_videos) + Drag-and-Drop Multi-GB Streaming Upload
  - Live Pipeline Runner (Start / Stop / Send Enter / Real-time Logs & FFmpeg Progress Bar)
  - Output Explorer (In-browser MP4 preview, WAV player, 1-Click Delete MP4 to Re-Render Blur/BGM)
  - Voice Refs & Custom Burmese Fonts Manager
"""

from __future__ import annotations

import json
import mimetypes
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

BASE_DIR = Path(__file__).resolve().parent.parent
UI_HTML_PATH = Path(__file__).resolve().parent / "web_ui.html"
CONFIG_JSON_PATH = BASE_DIR / "dub_config.json"
BLUR_PRESETS_PATH = BASE_DIR / "blur_presets.json"

VIDEO_EXTS = {".mp4", ".mov", ".mkv"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a"}
FONT_EXTS = {".ttf", ".otf"}

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_VIDEO_INFO_CACHE: dict[tuple[str, float, int], dict[str, Any]] = {}


def _find_ffmpeg_bins() -> tuple[str, str]:
    exe_ff = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    exe_fp = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    ff = shutil.which("ffmpeg") or shutil.which(exe_ff) or "ffmpeg"
    fp = shutil.which("ffprobe") or shutil.which(exe_fp) or "ffprobe"
    for cand in (
        BASE_DIR / exe_ff,
        BASE_DIR / "bin" / exe_ff,
        BASE_DIR / "ffmpeg" / "bin" / exe_ff,
        Path("C:/ffmpeg/bin") / exe_ff,
    ):
        if cand.exists():
            ff = str(cand)
            p_cand = cand.with_name(exe_fp)
            if p_cand.exists():
                fp = str(p_cand)
            break
    return ff, fp


FFMPEG_BIN, FFPROBE_BIN = _find_ffmpeg_bins()


def ensure_dirs() -> None:
    for d in ("input_short", "input_long", "input_videos", "output", "cache", "voice_refs", "fonts"):
        (BASE_DIR / d).mkdir(parents=True, exist_ok=True)


def load_json_safe(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_json_safe(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.move(str(tmp), str(path))


def _safe_resolve_under(root: Path, rel_path: str) -> Optional[Path]:
    try:
        clean_rel = rel_path.replace("\\", "/").lstrip("/")
        target = (root / clean_rel).resolve()
        root_res = root.resolve()
        if target == root_res or root_res in target.parents:
            return target
    except Exception:
        pass
    return None


def _sanitize_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    for bad in ('<', '>', ':', '"', '/', '\\', '|', '?', '*'):
        base = base.replace(bad, "_")
    return base.strip(" .") or f"upload_{int(time.time())}"


def probe_video_meta(video_path: Path) -> dict[str, Any]:
    st = video_path.stat()
    cache_key = (str(video_path), st.st_mtime, st.st_size)
    if cache_key in _VIDEO_INFO_CACHE:
        return _VIDEO_INFO_CACHE[cache_key]

    w, h, dur, fps = 1920, 1080, 60.0, 30.0
    probed = False
    if HAS_CV2:
        cap = cv2.VideoCapture(str(video_path))
        try:
            cw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            ch = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            cn = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            if cw > 0 and ch > 0 and cn > 0:
                w, h = cw, ch
                fps = round(cfps, 2) if cfps > 0 else 30.0
                dur = max(1.0, cn / max(1.0, cfps))
                probed = True
        finally:
            cap.release()

    if not probed:
        try:
            raw = subprocess.check_output(
                [
                    FFPROBE_BIN,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration:stream=codec_type,width,height,avg_frame_rate",
                    "-of",
                    "json",
                    str(video_path),
                ],
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
            )
            data = json.loads(raw)
            dur = max(1.0, float((data.get("format") or {}).get("duration") or 60.0))
            for stream in data.get("streams") or []:
                if stream.get("codec_type") == "video" and stream.get("width") and stream.get("height"):
                    w = int(stream["width"])
                    h = int(stream["height"])
                    fr = str(stream.get("avg_frame_rate") or "30/1")
                    if "/" in fr:
                        a, b = fr.split("/", 1)
                        try:
                            if float(b) > 0:
                                fps = round(float(a) / float(b), 2)
                        except Exception:
                            pass
                    break
        except Exception:
            pass

    meta = {
        "width": w,
        "height": h,
        "duration_sec": round(dur, 2),
        "fps": fps,
        "size_mb": round(st.st_size / (1024.0 * 1024.0), 1),
    }
    _VIDEO_INFO_CACHE[cache_key] = meta
    return meta


def extract_frame_jpeg(video_path: Path, time_sec: float, max_w: int = 960) -> Optional[bytes]:
    t = max(0.0, float(time_sec))
    max_w = max(240, min(1920, int(max_w)))

    if HAS_CV2:
        cap = cv2.VideoCapture(str(video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                fh, fw = bgr.shape[:2]
                if fw > max_w:
                    scale = max_w / float(fw)
                    bgr = cv2.resize(
                        bgr,
                        (max(2, int(round(fw * scale))), max(2, int(round(fh * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
                if ok_enc:
                    return buf.tobytes()
        finally:
            cap.release()

    # Zero-dependency FFmpeg MJPEG pipe fallback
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
                "-vf",
                f"scale='min(iw,{max_w})':-2",
                "-q:v",
                "4",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        if res.returncode == 0 and len(res.stdout) > 200:
            return res.stdout
    except Exception:
        pass
    return None


def auto_detect_blur_box_norm(video_path: Path) -> Optional[list[float]]:
    meta = probe_video_meta(video_path)
    w, h, dur = int(meta["width"]), int(meta["height"]), float(meta["duration_sec"])
    rw = 480
    rh = max(40, int(round(h * (rw / float(max(1, w))) / 2.0)) * 2)
    s_t = min(2.0, dur * 0.05)
    e_t = max(s_t + 0.5, dur - min(2.0, dur * 0.05))
    times = [float(x) for x in np.linspace(s_t, e_t, 18)]

    frames: list[np.ndarray] = []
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
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=8,
                )
                if res.returncode == 0 and len(res.stdout) >= expected:
                    frames.append(
                        np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape(rh, rw).astype(np.float32)
                    )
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


class JobManager:
    """Runs dub_all.py as a managed subprocess with live log streaming, \r progress, Stop & Send Enter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.logs: list[str] = []
        self.log_seq: int = 0
        self.progress_line: str = ""
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.last_exit_code: Optional[int] = None

    def is_running(self) -> bool:
        with self._lock:
            return self.proc is not None and self.proc.poll() is None

    def _append_log(self, line: str) -> None:
        with self._lock:
            self.logs.append(line)
            self.log_seq += 1
            if len(self.logs) > 2500:
                del self.logs[:500]

    def _reader_thread(self, proc: subprocess.Popen) -> None:
        buf: list[str] = []
        try:
            stream = proc.stdout
            if stream is not None:
                while True:
                    ch = stream.read(1)
                    if not ch:
                        break
                    if ch == "\r":
                        line = "".join(buf).strip()
                        buf.clear()
                        if line:
                            with self._lock:
                                self.progress_line = line
                    elif ch == "\n":
                        line = "".join(buf).rstrip()
                        buf.clear()
                        if line:
                            self._append_log(line)
                        with self._lock:
                            if self.progress_line and ("Ready in" in line or "Done [" in line):
                                self.progress_line = ""
                    else:
                        buf.append(ch)
                if buf:
                    rem = "".join(buf).strip()
                    if rem:
                        self._append_log(rem)
        except Exception as e:
            self._append_log(f"[Web Runner Error] {e}")
        finally:
            rc = proc.wait()
            with self._lock:
                self.last_exit_code = rc
                self.finished_at = time.time()
                self.progress_line = ""
                if self.proc is proc:
                    self.proc = None
            self._append_log(f"\n[Web Studio] Pipeline finished (exit_code={rc}).")

    def start(self) -> tuple[bool, str]:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                return False, "Dubbing pipeline is already running."

            dub_script = BASE_DIR / "dub_all.py"
            if not dub_script.exists():
                return False, f"dub_all.py not found in {BASE_DIR}"

            self.logs = [f"[Web Studio] Starting dub_all.py at {time.strftime('%H:%M:%S')}..."]
            self.log_seq = 1
            self.progress_line = ""
            self.started_at = time.time()
            self.finished_at = None
            self.last_exit_code = None

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            creationflags = 0
            if os.name == "nt":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

            self.proc = subprocess.Popen(
                [sys.executable, "-u", str(dub_script)],
                cwd=str(BASE_DIR),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
            t = threading.Thread(target=self._reader_thread, args=(self.proc,), daemon=True)
            t.start()
            return True, "Started"

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            proc = self.proc
            if proc is None or proc.poll() is not None:
                return False, "No active job."
            pid = proc.pid
        self._append_log("[Web Studio] Stopping pipeline...")
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
            return True, "Stopped"
        except Exception as e:
            return False, str(e)

    def send_enter(self) -> tuple[bool, str]:
        with self._lock:
            proc = self.proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return False, "Pipeline is not running."
            try:
                proc.stdin.write("\n")
                proc.stdin.flush()
            except Exception as e:
                return False, str(e)
        self._append_log("[Web Studio] Sent Enter (Continue) to pipeline.")
        return True, "Sent"

    def snapshot(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            running = self.proc is not None and self.proc.poll() is None
            total = self.log_seq
            if since <= 0:
                new_lines = list(self.logs[-400:])
            else:
                delta = total - since
                if delta <= 0:
                    new_lines = []
                else:
                    new_lines = list(self.logs[-min(delta, len(self.logs)) :])
            elapsed = 0.0
            if self.started_at is not None:
                end_t = time.time() if running else (self.finished_at or time.time())
                elapsed = max(0.0, end_t - self.started_at)
            return {
                "running": running,
                "seq": total,
                "lines": new_lines,
                "progress_line": self.progress_line,
                "elapsed_sec": round(elapsed, 1),
                "last_exit_code": self.last_exit_code,
            }


JOB_MGR = JobManager()


def list_input_videos() -> list[dict[str, Any]]:
    ensure_dirs()
    presets = load_json_safe(BLUR_PRESETS_PATH)
    items: list[dict[str, Any]] = []
    for folder in ("input_short", "input_long", "input_videos"):
        d = BASE_DIR / folder
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                meta = probe_video_meta(p)
                has_preset = (p.name in presets) or (p.stem in presets)
                items.append(
                    {
                        "folder": folder,
                        "name": p.name,
                        "stem": p.stem,
                        "rel_path": f"{folder}/{p.name}",
                        "has_preset": has_preset,
                        **meta,
                    }
                )
    return items


def list_outputs() -> list[dict[str, Any]]:
    ensure_dirs()
    out_root = BASE_DIR / "output"
    results: list[dict[str, Any]] = []
    for d in sorted(out_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        files: list[dict[str, Any]] = []
        mp4_rel: Optional[str] = None
        for f in sorted(d.iterdir()):
            if f.is_file():
                rel = f"{d.name}/{f.name}"
                ext = f.suffix.lower()
                if ext == ".mp4" and not f.name.endswith("_rendering.mp4"):
                    mp4_rel = rel
                files.append(
                    {
                        "name": f.name,
                        "rel_path": rel,
                        "ext": ext,
                        "size_mb": round(f.stat().st_size / (1024.0 * 1024.0), 2),
                    }
                )
        results.append(
            {
                "folder": d.name,
                "mp4_rel": mp4_rel,
                "has_mp4": mp4_rel is not None,
                "files": files,
            }
        )
    return results


def list_assets() -> dict[str, Any]:
    ensure_dirs()
    refs: list[dict[str, Any]] = []
    vr_root = BASE_DIR / "voice_refs"
    for p in sorted(vr_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            rel = p.relative_to(vr_root).as_posix()
            refs.append(
                {
                    "name": p.name,
                    "rel_path": rel,
                    "group": p.parent.name if p.parent != vr_root else "studio",
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                }
            )
    fonts: list[dict[str, Any]] = []
    ft_root = BASE_DIR / "fonts"
    for p in sorted(ft_root.iterdir()):
        if p.is_file() and p.suffix.lower() in FONT_EXTS:
            fonts.append(
                {
                    "name": p.name,
                    "rel_path": p.name,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                }
            )
    return {"voice_refs": refs, "fonts": fonts}


def _read_app_version() -> str:
    try:
        return (BASE_DIR / "version.txt").read_text(encoding="utf-8").strip() or "?"
    except Exception:
        return "?"


def check_gpu_health(override_url: Optional[str] = None) -> dict[str, Any]:
    cfg = load_json_safe(CONFIG_JSON_PATH)
    url_base = (override_url or str(cfg.get("gpu_server_url", "http://127.0.0.1:8000"))).strip()
    if not url_base:
        return {"online": False, "url": "", "error": "GPU Server URL is empty"}
    try:
        req = urllib.request.Request(url_base.rstrip("/") + "/health", method="GET")
        with _NO_PROXY_OPENER.open(req, timeout=3.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return {"online": True, "url": url_base, "info": data}
    except Exception as e:
        return {"online": False, "url": url_base, "error": str(e)}
    return {"online": False, "url": url_base, "error": "Unreachable"}


class DubStudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal quiet for frequent polling requests
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, ctype: str, status: int = 200, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        cl = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(cl) if cl > 0 else b"{}"
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def _serve_file_with_range(self, file_path: Path, download: bool = False) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_json({"error": "File not found"}, 404)
            return
        total_size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        if not ctype:
            ext = file_path.suffix.lower()
            ctype = {
                ".mp4": "video/mp4",
                ".wav": "audio/wav",
                ".mp3": "audio/mpeg",
                ".srt": "text/plain; charset=utf-8",
                ".ass": "text/plain; charset=utf-8",
            }.get(ext, "application/octet-stream")

        range_hdr = self.headers.get("Range")
        start = 0
        end = total_size - 1
        status = 200

        if range_hdr and range_hdr.startswith("bytes=") and total_size > 0:
            try:
                spec = range_hdr.replace("bytes=", "").split(",")[0].strip()
                s_str, e_str = spec.split("-", 1)
                if s_str:
                    start = int(s_str)
                if e_str:
                    end = min(total_size - 1, int(e_str))
                if start > end or start >= total_size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
            except Exception:
                start, end, status = 0, total_size - 1, 200

        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
        if download:
            fn_enc = urllib.parse.quote(file_path.name)
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{fn_enc}")
        self.end_headers()

        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(262144, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    break
                remaining -= len(chunk)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            if not UI_HTML_PATH.exists():
                self._send_json({"error": "web_ui.html missing"}, 500)
                return
            self._send_bytes(UI_HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/config":
            self._send_json(load_json_safe(CONFIG_JSON_PATH))
            return

        if path == "/api/presets":
            self._send_json(load_json_safe(BLUR_PRESETS_PATH))
            return

        if path == "/api/videos":
            self._send_json({"videos": list_input_videos()})
            return

        if path == "/api/outputs":
            self._send_json({"outputs": list_outputs()})
            return

        if path == "/api/assets":
            self._send_json(list_assets())
            return

        if path == "/api/gpu_health":
            url_ov = (qs.get("url") or [""])[0]
            _health = check_gpu_health(url_ov or None)
            _health["app_version"] = _read_app_version()
            self._send_json(_health)
            return

        if path == "/api/logs":
            since = int((qs.get("since") or ["0"])[0] or "0")
            self._send_json(JOB_MGR.snapshot(since=since))
            return

        if path == "/api/frame":
            rel = (qs.get("path") or [""])[0]
            t_sec = float((qs.get("t") or ["5.0"])[0] or "5.0")
            max_w = int((qs.get("max_w") or ["960"])[0] or "960")
            vpath = _safe_resolve_under(BASE_DIR, rel)
            if vpath is None or not vpath.exists() or vpath.parent.name not in ("input_short", "input_long", "input_videos"):
                self._send_json({"error": "Invalid video path"}, 404)
                return
            jpg = extract_frame_jpeg(vpath, t_sec, max_w=max_w)
            if jpg is None:
                self._send_json({"error": "Could not extract frame"}, 500)
                return
            self._send_bytes(jpg, "image/jpeg", cache="no-store")
            return

        if path == "/api/file":
            scope = (qs.get("scope") or [""])[0]
            rel = (qs.get("path") or [""])[0]
            download = (qs.get("download") or ["0"])[0] == "1"
            scope_map = {
                "output": BASE_DIR / "output",
                "voice_refs": BASE_DIR / "voice_refs",
                "fonts": BASE_DIR / "fonts",
            }
            root = scope_map.get(scope)
            if root is None:
                self._send_json({"error": "Invalid scope"}, 400)
                return
            fpath = _safe_resolve_under(root, rel)
            if fpath is None:
                self._send_json({"error": "Forbidden path"}, 403)
                return
            self._serve_file_with_range(fpath, download=download)
            return

        self._send_json({"error": f"Unknown endpoint: {path}"}, 404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path == "/api/config":
                body = self._read_json_body()
                existing = load_json_safe(CONFIG_JSON_PATH)
                existing.update(body)
                save_json_safe(CONFIG_JSON_PATH, existing)
                self._send_json({"ok": True, "config": existing})
                return

            if path == "/api/presets":
                body = self._read_json_body()
                video_name = str(body.get("video_name") or "").strip()
                preset_data = body.get("preset")
                if not video_name or not isinstance(preset_data, dict):
                    self._send_json({"error": "video_name and preset dict required"}, 400)
                    return
                presets = load_json_safe(BLUR_PRESETS_PATH)
                presets[video_name] = preset_data
                save_json_safe(BLUR_PRESETS_PATH, presets)
                self._send_json({"ok": True, "presets": presets})
                return

            if path == "/api/presets_delete":
                body = self._read_json_body()
                video_name = str(body.get("video_name") or "").strip()
                video_stem = str(body.get("video_stem") or "").strip()
                presets = load_json_safe(BLUR_PRESETS_PATH)
                removed = False
                for k in (video_name, video_stem):
                    if k and k in presets:
                        del presets[k]
                        removed = True
                if removed:
                    save_json_safe(BLUR_PRESETS_PATH, presets)
                self._send_json({"ok": True, "removed": removed, "presets": presets})
                return

            if path == "/api/auto_blur":
                body = self._read_json_body()
                rel = str(body.get("path") or "")
                vpath = _safe_resolve_under(BASE_DIR, rel)
                if vpath is None or not vpath.exists():
                    self._send_json({"error": "Video not found"}, 404)
                    return
                box = auto_detect_blur_box_norm(vpath)
                if box is None:
                    self._send_json({"ok": False, "box": None, "message": "တရုတ်စာတန်းနေရာ Auto မတွေ့ပါ — Mouse နဲ့ တိုက်ရိုက်ဆွဲသတ်မှတ်နိုင်ပါသည်"})
                else:
                    self._send_json({"ok": True, "box": box})
                return

            if path == "/api/upload_video":
                folder = (qs.get("folder") or ["input_short"])[0]
                if folder not in ("input_short", "input_long", "input_videos"):
                    self._send_json({"error": "Invalid target folder"}, 400)
                    return
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename") or "video.mp4")
                safe_name = _sanitize_filename(raw_name)
                if Path(safe_name).suffix.lower() not in VIDEO_EXTS:
                    self._send_json({"error": "Only .mp4, .mov, .mkv allowed"}, 400)
                    return
                cl = int(self.headers.get("Content-Length") or "0")
                dest = BASE_DIR / folder / safe_name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as out_f:
                    rem = cl
                    while rem > 0:
                        chunk = self.rfile.read(min(1048576, rem))
                        if not chunk:
                            break
                        out_f.write(chunk)
                        rem -= len(chunk)
                self._send_json({"ok": True, "rel_path": f"{folder}/{safe_name}", "name": safe_name})
                return

            if path == "/api/delete_video":
                body = self._read_json_body()
                rel = str(body.get("path") or "")
                vpath = _safe_resolve_under(BASE_DIR, rel)
                if vpath is None or not vpath.exists() or vpath.parent.name not in ("input_short", "input_long", "input_videos"):
                    self._send_json({"error": "Invalid video path"}, 404)
                    return
                vpath.unlink()
                self._send_json({"ok": True})
                return

            if path == "/api/upload_asset":
                scope = (qs.get("scope") or ["voice_refs"])[0]
                if scope not in ("voice_refs", "fonts"):
                    self._send_json({"error": "Invalid asset scope"}, 400)
                    return
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename") or "file.bin")
                safe_name = _sanitize_filename(raw_name)
                ext = Path(safe_name).suffix.lower()
                if scope == "voice_refs" and ext not in AUDIO_EXTS:
                    self._send_json({"error": "Only .wav/.mp3/.m4a allowed for voice_refs"}, 400)
                    return
                if scope == "fonts" and ext not in FONT_EXTS:
                    self._send_json({"error": "Only .ttf/.otf allowed for fonts"}, 400)
                    return
                cl = int(self.headers.get("Content-Length") or "0")
                dest = BASE_DIR / scope / safe_name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as out_f:
                    rem = cl
                    while rem > 0:
                        chunk = self.rfile.read(min(524288, rem))
                        if not chunk:
                            break
                        out_f.write(chunk)
                        rem -= len(chunk)
                self._send_json({"ok": True, "name": safe_name})
                return

            if path == "/api/delete_output_mp4":
                body = self._read_json_body()
                folder = str(body.get("folder") or "")
                out_dir = _safe_resolve_under(BASE_DIR / "output", folder)
                if out_dir is None or not out_dir.exists() or not out_dir.is_dir():
                    self._send_json({"error": "Output folder not found"}, 404)
                    return
                deleted: list[str] = []
                for f in out_dir.glob("*.mp4"):
                    f.unlink()
                    deleted.append(f.name)
                self._send_json({"ok": True, "deleted": deleted})
                return

            if path == "/api/open_folder":
                body = self._read_json_body()
                rel = str(body.get("path") or "output")
                target = _safe_resolve_under(BASE_DIR, rel)
                if target is None or not target.exists():
                    self._send_json({"error": "Folder not found"}, 404)
                    return
                if os.name == "nt":
                    os.startfile(str(target))  # type: ignore[attr-defined]
                self._send_json({"ok": True})
                return

            if path == "/api/run_start":
                ok, msg = JOB_MGR.start()
                self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
                return

            if path == "/api/run_stop":
                ok, msg = JOB_MGR.stop()
                self._send_json({"ok": ok, "message": msg})
                return

            if path == "/api/send_enter":
                ok, msg = JOB_MGR.send_enter()
                self._send_json({"ok": ok, "message": msg})
                return

            self._send_json({"error": f"Unknown POST endpoint: {path}"}, 404)
        except Exception as e:
            self._send_json({"error": str(e)}, 500)


def _find_free_port(host: str, preferred: int = 7860) -> int:
    for port in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def serve_web_app(host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True) -> None:
    ensure_dirs()
    actual_port = _find_free_port(host, port)
    server = ThreadingHTTPServer((host, actual_port), DubStudioHandler)
    url = f"http://{host}:{actual_port}"

    print("========================================================================")
    print("   Myanmar AI Auto-Dubbing — Web Studio (Blur + Settings + Runner)")
    print("========================================================================")
    print(f"   Web App URL : {url}")
    print(f"   Project Dir : {BASE_DIR}")
    print("   Close this window or press Ctrl+C to stop the Web App.")
    print("========================================================================\n")

    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Web Studio] Shutting down...")
    finally:
        if JOB_MGR.is_running():
            JOB_MGR.stop()
        server.server_close()
