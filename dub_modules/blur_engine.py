"""Chinese hardsub auto-detector, blur_presets.json loader, feathered PGM mask, dynamic blur & subtitle alignment."""

import json
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from auto_hardware import HardwareProfile
from dub_modules import config as cfg
from dub_modules.models import DialogueLine


def _norm_box_to_even_pixels(
    x_frac: float, y_frac: float, w_frac: float, h_frac: float, target_w: int, target_h: int
) -> tuple[int, int, int, int]:
    bx = max(0, int(round(x_frac * target_w / 2.0)) * 2)
    by = max(0, int(round(y_frac * target_h / 2.0)) * 2)
    bw = max(32, int(round(w_frac * target_w / 2.0)) * 2)
    bh = max(32, int(round(h_frac * target_h / 2.0)) * 2)
    if bx + bw > target_w:
        bw = max(32, ((target_w - bx) // 2) * 2)
    if by + bh > target_h:
        bh = max(32, ((target_h - by) // 2) * 2)
    return bx, by, bw, bh

def _sample_gray_frames_for_sub_detect(
    video_path: Path,
    times_sec: list[float],
    rw: int,
    rh: int,
    hw: HardwareProfile,
) -> list[np.ndarray]:
    """Samples lightweight grayscale frames via cv2 if installed, else dependency-free ffmpeg pipe."""
    frames: list[np.ndarray] = []
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        try:
            for t in times_sec:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    small = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
                    gray = (
                        0.299 * small[:, :, 2]
                        + 0.587 * small[:, :, 1]
                        + 0.114 * small[:, :, 0]
                    ).astype(np.float32)
                    frames.append(gray)
        finally:
            cap.release()
        if len(frames) >= 4:
            return frames
    except Exception:
        frames = []

    expected_bytes = rw * rh
    for t in times_sec:
        try:
            res = subprocess.run(
                [
                    hw.ffmpeg_bin,
                    "-v",
                    "error",
                    "-ss",
                    f"{max(0.0, t):.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={rw}:{rh}:flags=bilinear,format=gray",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            if res.returncode == 0 and len(res.stdout) >= expected_bytes:
                arr = np.frombuffer(res.stdout[:expected_bytes], dtype=np.uint8).reshape(rh, rw)
                frames.append(arr.astype(np.float32))
        except Exception:
            continue
    return frames

def load_effective_blur_settings(video_path: Path) -> dict:
    """
    Resolves blur & subtitle settings for a specific video:
    1. Starts with global dub_config.json defaults
    2. If `blur_presets.json` has an entry matching `video_path.name` or `video_path.stem`,
       overrides with that video's custom tuned settings from `blur_tuner.py`!
    """
    settings = {
        "mode": (cfg.CHINESE_SUB_BLUR_MODE or "auto").strip().lower(),
        "style": (cfg.CHINESE_SUB_BLUR_STYLE or "frosted").strip().lower(),
        "strength": int(cfg.CHINESE_SUB_BLUR_STRENGTH),
        "tint": float(cfg.CHINESE_SUB_BLUR_TINT),
        "dynamic": bool(cfg.CHINESE_SUB_BLUR_DYNAMIC),
        "manual_box": list(cfg.CHINESE_SUB_BLUR_MANUAL_BOX),
        "align_my_sub": bool(cfg.CHINESE_SUB_BLUR_ALIGN_MY_SUB),
        "margin_v_offset": int(cfg.SUBTITLE_MARGIN_V_OFFSET),
        "font_size_override": None,
        "source": "global",
    }

    if cfg.BLUR_PRESETS_PATH.exists():
        try:
            presets = json.loads(cfg.BLUR_PRESETS_PATH.read_text(encoding="utf-8"))
            if isinstance(presets, dict):
                ov = presets.get(video_path.name) or presets.get(video_path.stem)
                if isinstance(ov, dict):
                    if ov.get("mode") in ("auto", "manual", "off"):
                        settings["mode"] = str(ov["mode"]).lower()
                    if ov.get("style") in ("frosted", "feathered", "box", "delogo"):
                        settings["style"] = str(ov["style"]).lower()
                    if ov.get("strength") is not None:
                        settings["strength"] = max(4, min(32, int(ov["strength"])))
                    if ov.get("tint") is not None:
                        settings["tint"] = max(0.0, min(0.65, float(ov["tint"])))
                    if ov.get("dynamic") is not None:
                        settings["dynamic"] = bool(ov["dynamic"])
                    if isinstance(ov.get("manual_box"), list) and len(ov["manual_box"]) == 4:
                        settings["manual_box"] = [float(v) for v in ov["manual_box"]]
                    if ov.get("align_my_sub") is not None:
                        settings["align_my_sub"] = bool(ov["align_my_sub"])
                    if ov.get("margin_v_offset") is not None:
                        settings["margin_v_offset"] = max(-250, min(250, int(ov["margin_v_offset"])))
                    if ov.get("font_size") is not None:
                        settings["font_size_override"] = max(32, min(140, int(ov["font_size"])))
                    settings["source"] = f"preset({video_path.name})"
        except Exception as e:
            print(f"  [Blur Preset Warn] Could not read blur_presets.json: {e}")
    return settings

def _write_feathered_mask_pgm(mask_path: Path, bw: int, bh: int) -> None:
    """
    Generates a smooth cosine-feathered grayscale PGM alpha mask (zero external dependencies).
    Edges fade gently from 0 -> 255 so the blurred subtitle band melts naturally into the frame
    without harsh rectangular box borders.
    """
    fx = max(6, min(26, int(round(bw * 0.045))))
    fy = max(5, min(16, int(round(bh * 0.16))))

    x_env = np.ones(bw, dtype=np.float32)
    if fx * 2 < bw:
        ramp_x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fx, dtype=np.float32)))
        x_env[:fx] = ramp_x
        x_env[-fx:] = ramp_x[::-1]

    y_env = np.ones(bh, dtype=np.float32)
    if fy * 2 < bh:
        ramp_y = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fy, dtype=np.float32)))
        y_env[:fy] = ramp_y
        y_env[-fy:] = ramp_y[::-1]

    mask_2d = np.clip(np.outer(y_env, x_env) * 255.0, 0.0, 255.0).astype(np.uint8)
    header = f"P5\n{bw} {bh}\n255\n".encode("ascii")
    mask_path.write_bytes(header + mask_2d.tobytes())

def _build_dynamic_blur_enable_expr(
    dialogue_lines: Optional[list[DialogueLine]],
    total_dur_sec: float,
    pad_before: float = 0.30,
    pad_after: float = 0.40,
    max_intervals: int = 110,
) -> Optional[str]:
    """
    Builds a compact FFmpeg `enable='between(t,s,e)+...'` expression covering only spoken dialogue
    windows, so silent/scenic/intro/outro scenes remain 100% clean and unblurred!
    Automatically merges short gaps so the blur never flickers between consecutive lines.
    """
    if not dialogue_lines:
        return None

    raw_spans = sorted(
        (
            max(0.0, float(l.start_sec) - pad_before),
            min(max(1.0, total_dur_sec), float(l.end_sec) + pad_after),
        )
        for l in dialogue_lines
        if float(l.end_sec) > float(l.start_sec)
    )
    if not raw_spans:
        return None

    def _merge(spans: list[tuple[float, float]], gap_thresh: float) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = [spans[0]]
        for s, e in spans[1:]:
            ps, pe = out[-1]
            if s <= pe + gap_thresh:
                out[-1] = (ps, max(pe, e))
            else:
                out.append((s, e))
        return out

    merged = _merge(raw_spans, 1.2)
    gap_try = 1.8
    while len(merged) > max_intervals and gap_try <= 18.0:
        merged = _merge(merged, gap_try)
        gap_try *= 1.45

    if len(merged) > max_intervals:
        return None

    covered = sum(e - s for s, e in merged)
    if total_dur_sec > 1.0 and (covered / total_dur_sec) >= 0.93:
        # Almost continuous speech -> always-on is faster & visually identical
        return None

    expr = "+".join(f"between(t,{s:.2f},{e:.2f})" for s, e in merged)
    while len(expr) > 3500 and len(merged) > 4:
        gap_try = max(2.5, gap_try * 1.4)
        merged = _merge(merged, gap_try)
        expr = "+".join(f"between(t,{s:.2f},{e:.2f})" for s, e in merged)
        if gap_try > 60.0:
            break
    return expr if len(expr) <= 3800 else None

def detect_chinese_subtitle_blur_box(
    video_path: Path,
    vinfo: dict,
    target_w: int,
    target_h: int,
    hw: HardwareProfile,
    dialogue_lines: Optional[list[DialogueLine]] = None,
    blur_settings: Optional[dict] = None,
) -> Optional[tuple[int, int, int, int]]:
    """
    Returns pixel blur rectangle (x, y, w, h) in target_w x target_h coordinates for covering
    original Chinese hardsubs, or None if blur is disabled / not needed.
    Supports per-video overrides from `blur_presets.json` and global `dub_config.json`.
    """
    bcfg = blur_settings if blur_settings is not None else load_effective_blur_settings(video_path)
    mode = str(bcfg.get("mode", "auto")).strip().lower()
    if mode == "off":
        print(f"  -> [Chinese Sub Blur] Disabled (mode=off | {bcfg.get('source', 'global')}).")
        return None

    is_landscape = target_w > target_h
    m_box = bcfg.get("manual_box")
    if mode == "manual" and isinstance(m_box, list) and len(m_box) == 4:
        xf, yf, wf, hf = [float(v) for v in m_box]
        box = _norm_box_to_even_pixels(xf, yf, wf, hf, target_w, target_h)
        print(
            f"  -> [Chinese Sub Blur Manual | {bcfg.get('source', 'global')}] "
            f"x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]} "
            f"(style={bcfg.get('style')}, str={bcfg.get('strength')}, dyn={bcfg.get('dynamic')})"
        )
        return box

    total_dur = max(1.0, float(vinfo.get("duration_sec") or 0.0))
    sample_times: list[float] = []
    if dialogue_lines and len(dialogue_lines) >= 6:
        mids = [
            0.5 * (float(l.start_sec) + float(l.end_sec))
            for l in dialogue_lines
            if 0.5 < float(l.start_sec) < max(1.0, total_dur - 1.0)
        ]
        if len(mids) >= 6:
            idxs = np.linspace(0, len(mids) - 1, min(24, len(mids))).astype(int)
            sample_times = [mids[i] for i in idxs]

    if not sample_times:
        s_t = min(2.0, total_dur * 0.05)
        e_t = max(s_t + 0.5, total_dur - min(2.0, total_dur * 0.05))
        sample_times = [float(x) for x in np.linspace(s_t, e_t, 24)]

    rw = 480
    rh = max(40, int(round(target_h * (rw / float(target_w)) / 2.0)) * 2)
    frames = _sample_gray_frames_for_sub_detect(video_path, sample_times, rw, rh, hw)

    if len(frames) >= 4:
        arr = np.stack(frames, axis=0)
        dx = np.abs(np.diff(arr, axis=2))
        bright = arr[:, :, :-1] > 180.0
        bright_dil = bright.copy()
        for shift in (1, 2):
            bright_dil[:, :, shift:] |= bright[:, :, :-shift]
            bright_dil[:, :, :-shift] |= bright[:, :, shift:]
        text_mask = (dx > 40.0) & bright_dil

        x0, x1 = int(rw * 0.18), int(rw * 0.82)
        y0, y1 = int(rh * 0.52), int(rh * 0.96)
        row_hits = np.mean(text_mask[:, :, x0:x1], axis=2)
        row_score = np.percentile(row_hits, 80, axis=0)
        row_score[:y0] = 0.0
        row_score[y1:] = 0.0

        peak = float(np.max(row_score)) if row_score.size else 0.0
        if peak >= 0.055:
            peak_y = int(np.argmax(row_score))
            max_gap = max(2, int(rh * 0.025))
            top_y = peak_y
            gap = 0
            for r in range(peak_y - 1, y0 - 1, -1):
                if row_score[r] >= max(0.025, peak * 0.28):
                    top_y = r
                    gap = 0
                else:
                    gap += 1
                    if gap > max_gap:
                        break
            bot_y = peak_y
            gap = 0
            for r in range(peak_y + 1, y1):
                if row_score[r] >= max(0.025, peak * 0.28):
                    bot_y = r
                    gap = 0
                else:
                    gap += 1
                    if gap > max_gap:
                        break

            yt_frac = max(0.45, top_y / float(rh) - 0.008)
            yb_frac = min(0.99, (bot_y + 1) / float(rh) + 0.008)
            h_frac = yb_frac - yt_frac
            if h_frac < 0.048:
                mid_y = 0.5 * (yt_frac + yb_frac)
                yt_frac = max(0.45, mid_y - 0.024)
                yb_frac = min(0.99, mid_y + 0.024)
            elif h_frac > 0.13:
                mid_y = peak_y / float(rh)
                yt_frac = max(0.45, mid_y - 0.065)
                yb_frac = min(0.99, mid_y + 0.065)

            band = text_mask[:, top_y : bot_y + 1, :]
            col_score = np.percentile(np.mean(band, axis=1), 90, axis=0)
            col_score[: int(rw * 0.08)] = 0.0
            col_score[int(rw * 0.92) :] = 0.0
            c_peak = float(np.max(col_score)) if col_score.size else 0.0
            act_x = np.flatnonzero(col_score >= max(0.028, c_peak * 0.24))
            min_half_w = 0.28 if is_landscape else 0.35
            max_half_w = 0.36 if is_landscape else 0.42
            if act_x.size > 0:
                xl = max(0.08, act_x[0] / float(rw) - 0.03)
                xr = min(0.92, (act_x[-1] + 1) / float(rw) + 0.03)
                half_w = min(max_half_w, max(0.50 - xl, xr - 0.50, min_half_w))
            else:
                half_w = min_half_w
            xl_frac = max(0.08, 0.50 - half_w)
            xr_frac = min(0.92, 0.50 + half_w)

            box = _norm_box_to_even_pixels(
                xl_frac, yt_frac, xr_frac - xl_frac, yb_frac - yt_frac, target_w, target_h
            )
            print(
                f"  -> [Chinese Sub Blur Auto-Detected] x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]} "
                f"(w={(xr_frac-xl_frac)*100:.0f}%, y={yt_frac*100:.1f}%..{yb_frac*100:.1f}% | "
                f"style={bcfg.get('style')} | score={peak:.2f})"
            )
            return box

    if cfg.CHINESE_SUB_BLUR_FALLBACK_BOX:
        if is_landscape:
            box = _norm_box_to_even_pixels(0.16, 0.835, 0.68, 0.072, target_w, target_h)
        else:
            box = _norm_box_to_even_pixels(0.10, 0.76, 0.80, 0.068, target_w, target_h)
        print(
            f"  -> [Chinese Sub Blur Fallback] Compact bottom bar: "
            f"x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]}"
        )
        return box

    print("  -> [Chinese Sub Blur] No Chinese hardsubs detected -> keeping video unblurred.")
    return None

def compute_ass_margin_v_for_blur_box(
    blur_box: Optional[tuple[int, int, int, int]],
    target_w: int,
    target_h: int,
    blur_settings: Optional[dict] = None,
) -> Optional[int]:
    """Centers the Burmese Neon High subtitle cleanly on top of the blurred Chinese subtitle band."""
    align = bool(blur_settings.get("align_my_sub", cfg.CHINESE_SUB_BLUR_ALIGN_MY_SUB)) if blur_settings else cfg.CHINESE_SUB_BLUR_ALIGN_MY_SUB
    offset_px = int(blur_settings.get("margin_v_offset", cfg.SUBTITLE_MARGIN_V_OFFSET)) if blur_settings else cfg.SUBTITLE_MARGIN_V_OFFSET
    if not (align and blur_box is not None):
        return None
    _, by, _, bh = blur_box
    is_landscape = target_w > target_h
    fs_ov = blur_settings.get("font_size_override") if blur_settings else None
    font_size = (
        int(fs_ov)
        if fs_ov is not None and int(fs_ov) > 0
        else (cfg.SUBTITLE_FONT_SIZE_LANDSCAPE if is_landscape else cfg.SUBTITLE_FONT_SIZE_PORTRAIT)
    )
    blur_mid_y = by + 0.5 * bh
    text_bottom_y = min(target_h - 24, int(round(blur_mid_y + 0.45 * font_size)))
    base_mv = max(24, int(target_h - text_bottom_y))
    return max(20, min(target_h - 40, base_mv + offset_px))
