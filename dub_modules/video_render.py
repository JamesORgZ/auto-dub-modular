"""Video probing, equal <=15min chunk splitting, HEVC NVENC/x265 live-progress rendering."""

import json
import math
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

from auto_hardware import HardwareProfile
from dub_modules import config as cfg
from dub_modules.blur_engine import (
    _build_dynamic_blur_enable_expr,
    _write_feathered_mask_pgm,
    load_effective_blur_settings,
)
from dub_modules.gpu_client import request_gpu_server_free_vram
from dub_modules.models import DialogueLine


_HEVC_NVENC_AVAILABLE: Optional[bool] = None

def probe_video_info(video_path: Path, hw: HardwareProfile) -> dict:
    """Probes width, height, fps, duration_sec, and audio stream presence via ffprobe."""
    cmd = [
        hw.ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
        "-of",
        "json",
        str(video_path),
    ]
    raw = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace")
    data = json.loads(raw)

    dur = float((data.get("format") or {}).get("duration") or 0.0)
    width, height, fps = 1080, 1920, 30.0
    has_audio = False

    for st in data.get("streams") or []:
        ctype = st.get("codec_type")
        if ctype == "audio":
            has_audio = True
        elif ctype == "video" and st.get("width") and st.get("height"):
            width = int(st["width"])
            height = int(st["height"])
            fr_str = st.get("avg_frame_rate") or st.get("r_frame_rate") or "30/1"
            if "/" in str(fr_str):
                num_s, den_s = str(fr_str).split("/", 1)
                try:
                    num, den = float(num_s), float(den_s)
                    if den > 0 and num > 0:
                        fps = num / den
                except Exception:
                    pass
            else:
                try:
                    fps = float(fr_str)
                except Exception:
                    pass

    return {
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "duration_sec": dur,
        "has_audio": has_audio,
    }

def compute_target_1080p_size(
    src_w: int, src_h: int, short_side: Optional[int] = None
) -> tuple[int, int]:
    if short_side is None:
        short_side = cfg.FINAL_VIDEO_SHORT_SIDE
    """Preserves aspect ratio while targeting 1080 on the short side (Portrait 1080x1920 / Landscape 1920x1080)."""
    short_side = max(360, int(short_side) // 2 * 2)
    if src_w <= 0 or src_h <= 0:
        return 1080, 1920
    if src_h >= src_w:
        tw = short_side
        th = max(2, int(round(src_h * (short_side / float(src_w)) / 2.0)) * 2)
    else:
        th = short_side
        tw = max(2, int(round(src_w * (short_side / float(src_h)) / 2.0)) * 2)
    return tw, th

def compute_equal_chunks(
    total_dur_sec: float, max_chunk_sec: Optional[float] = None
) -> list[tuple[float, float]]:
    if max_chunk_sec is None:
        max_chunk_sec = cfg.LONG_CHUNK_MAX_SEC
    """
    Splits a long video into EQUAL-duration chunks where EVERY chunk is strictly <= max_chunk_sec (15 min).
    Example: 65 min -> 5 chunks x 13.0 min | 100 min -> 7 chunks x 14.29 min | 120 min -> 8 chunks x 15.0 min.
    """
    max_c = max(60.0, float(max_chunk_sec))
    if total_dur_sec <= 0.0:
        return []
    num_chunks = max(1, int(math.ceil(total_dur_sec / max_c)))
    chunk_dur = total_dur_sec / float(num_chunks)
    spans: list[tuple[float, float]] = []
    for i in range(num_chunks):
        s_t = round(i * chunk_dur, 3)
        e_t = round(total_dur_sec if i == num_chunks - 1 else (i + 1) * chunk_dur, 3)
        spans.append((s_t, e_t))
    return spans

def check_hevc_nvenc_available(hw: HardwareProfile) -> bool:
    global _HEVC_NVENC_AVAILABLE
    if _HEVC_NVENC_AVAILABLE is not None:
        return _HEVC_NVENC_AVAILABLE
    try:
        res = subprocess.run(
            [
                hw.ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.1:r=30",
                "-c:v",
                "hevc_nvenc",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        _HEVC_NVENC_AVAILABLE = res.returncode == 0
    except Exception:
        _HEVC_NVENC_AVAILABLE = False
    return _HEVC_NVENC_AVAILABLE

def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    return f"{h}:{m:02d}:{ss:02d}" if h > 0 else f"{m:02d}:{ss:02d}"

def _run_ffmpeg_with_progress(
    cmd: list[str],
    cwd: Path,
    total_dur_sec: float,
    label: str = "Final MP4",
) -> tuple[int, str]:
    """
    Runs FFmpeg with `-progress pipe:1 -nostats`, printing live progress (%, elapsed/total,
    fps, speed, ETA, output MB) every ~2 seconds while draining stderr safely in a background thread.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    stderr_tail: list[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        for raw_line in proc.stderr:
            line = raw_line.strip()
            if not line:
                continue
            low_l = line.lower()
            if low_l.startswith(("configuration:", "ffmpeg version", "built with", "libav", "libsw", "libpostproc")):
                continue
            stderr_tail.append(line)
            if len(stderr_tail) > 24:
                del stderr_tail[0]

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    t_start = time.time()
    last_print = 0.0
    cur_sec = 0.0
    cur_fps = ""
    cur_speed = ""
    cur_bytes = 0
    printed_any = False

    if proc.stdout is not None:
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()

            if k == "out_time_us":
                try:
                    us = int(v)
                    if us >= 0:
                        cur_sec = us / 1_000_000.0
                except Exception:
                    pass
            elif k == "out_time_ms" and cur_sec <= 0.0:
                try:
                    ms_val = int(v)
                    if ms_val >= 0:
                        cur_sec = ms_val / 1_000_000.0
                except Exception:
                    pass
            elif k == "fps":
                cur_fps = v
            elif k == "speed":
                cur_speed = v
            elif k == "total_size":
                try:
                    cur_bytes = max(0, int(v))
                except Exception:
                    pass
            elif k == "progress":
                now = time.time()
                is_end = v == "end"
                if is_end or (now - last_print >= 2.0):
                    last_print = now
                    pct = (
                        min(100.0, (cur_sec / total_dur_sec) * 100.0)
                        if total_dur_sec > 0.1
                        else 0.0
                    )
                    elapsed = max(0.1, now - t_start)
                    if total_dur_sec > 0.1 and cur_sec > 1.0 and not is_end:
                        rate = cur_sec / elapsed
                        eta_s = max(0.0, (total_dur_sec - cur_sec) / max(0.01, rate))
                        eta_str = _fmt_mmss(eta_s)
                    elif is_end:
                        eta_str = "00:00"
                    else:
                        eta_str = "--:--"

                    mb_str = f"{cur_bytes / (1024.0 * 1024.0):.1f} MB"
                    fps_str = f"{cur_fps} fps" if cur_fps else ""
                    spd_str = f"({cur_speed})" if cur_speed and cur_speed != "N/A" else ""
                    print(
                        f"\r     [{label}] {pct:5.1f}% | {_fmt_mmss(cur_sec)} / {_fmt_mmss(total_dur_sec)} "
                        f"| {fps_str} {spd_str} | ETA {eta_str} | {mb_str}   ",
                        end="",
                        flush=True,
                    )
                    printed_any = True

    rc = proc.wait()
    err_thread.join(timeout=3.0)
    if printed_any:
        print("", flush=True)
    return rc, "\n".join(stderr_tail[-10:])

def render_final_mp4(
    source_video: Path,
    dub_wav: Path,
    bg_wav: Path,
    ass_path: Optional[Path],
    out_mp4: Path,
    vinfo: dict,
    hw: HardwareProfile,
    blur_box: Optional[tuple[int, int, int, int]] = None,
    blur_settings: Optional[dict] = None,
    dialogue_lines: Optional[list[DialogueLine]] = None,
) -> None:
    """
    Fast High-Quality Final MP4 Renderer:
    - HEVC (H.265) high quality + small file size (NVENC p4 + NVDEC CUDA decode, auto fallback)
    - 1080p 30fps (or configured FPS)
    - Smart Upscale: Lanczos + Unsharp ONLY when source < 1080p
    - Supports 4 Chinese Subtitle Cover Styles:
      * frosted   -> Feathered soft-edge BoxBlur + subtle dark frosted glass tint (cleanest & readable!)
      * feathered -> Feathered soft-edge BoxBlur (no harsh rectangular edges)
      * box       -> Classic rectangular BoxBlur
      * delogo    -> Border-pixel interpolation erase
    - Dynamic Timing Blur: shows blur ONLY during dialogue windows (clean scenic/silent shots!)
    - Applies BOTH Blur AND Burmese ASS Hardsub BEFORE FPS conversion -> 2x faster rendering!
    - Uses universal `-filter_complex` (compatible with FFmpeg 4, 5, 6, 7 & 8.0+)
    - Live Terminal Progress bar (%, timestamp, fps, speed, ETA, MB)
    """
    if not cfg.RENDER_FINAL_MP4:
        return

    src_w = int(vinfo.get("width", 1080))
    src_h = int(vinfo.get("height", 1920))
    total_dur_sec = max(1.0, float(vinfo.get("duration_sec") or 0.0))
    target_w, target_h = compute_target_1080p_size(src_w, src_h, cfg.FINAL_VIDEO_SHORT_SIDE)
    needs_upscale = min(src_w, src_h) < min(target_w, target_h)

    bcfg = blur_settings if blur_settings is not None else load_effective_blur_settings(source_video)
    blur_style = str(bcfg.get("style", cfg.CHINESE_SUB_BLUR_STYLE)).strip().lower()
    blur_strength = max(4, min(32, int(bcfg.get("strength", cfg.CHINESE_SUB_BLUR_STRENGTH))))
    blur_tint = max(0.0, min(0.65, float(bcfg.get("tint", cfg.CHINESE_SUB_BLUR_TINT))))
    blur_dynamic = bool(bcfg.get("dynamic", cfg.CHINESE_SUB_BLUR_DYNAMIC))

    use_nvenc = check_hevc_nvenc_available(hw)
    if use_nvenc:
        request_gpu_server_free_vram(cfg.GPU_SERVER_URL, reason="HEVC NVENC Final Render")

    pre_parts: list[str] = []
    if cfg.ENABLE_VIDEO_UPSCALE and needs_upscale:
        pre_parts.append(f"scale={target_w}:{target_h}:flags=lanczos")
        pre_parts.append("unsharp=3:3:0.35:3:3:0.0")
    elif (src_w, src_h) != (target_w, target_h):
        pre_parts.append(f"scale={target_w}:{target_h}:flags=lanczos")
    pre_parts.append("format=yuv420p")

    with tempfile.TemporaryDirectory() as rtmp:
        rtmp_dir = Path(rtmp)
        burn_sub = (
            cfg.BURN_SUBTITLES_INTO_MP4
            and ass_path is not None
            and ass_path.exists()
            and ass_path.stat().st_size > 20
        )

        # Apply ASS hardsub at native FPS BEFORE any fps conversion
        post_parts: list[str] = []
        if burn_sub and ass_path is not None:
            shutil.copyfile(str(ass_path), str(rtmp_dir / "sub.ass"))
            # Optional portable fonts/ directory support if user places custom .ttf files there
            fonts_dir = cfg.BASE_DIR / "fonts"
            if fonts_dir.exists() and any(fonts_dir.glob("*.ttf")):
                local_fonts = rtmp_dir / "fonts"
                local_fonts.mkdir(exist_ok=True)
                for fpath in fonts_dir.glob("*.ttf"):
                    shutil.copyfile(str(fpath), str(local_fonts / fpath.name))
                for fpath in fonts_dir.glob("*.otf"):
                    shutil.copyfile(str(fpath), str(local_fonts / fpath.name))
                post_parts.append("ass=sub.ass:fontsdir=fonts")
            else:
                post_parts.append("ass=sub.ass")
        if cfg.FINAL_VIDEO_FPS > 0:
            post_parts.append(f"fps={cfg.FINAL_VIDEO_FPS}")
        post_parts.append("format=yuv420p")

        enable_expr = (
            _build_dynamic_blur_enable_expr(dialogue_lines, total_dur_sec)
            if (blur_box is not None and blur_dynamic)
            else None
        )
        enable_opt = f":enable='{enable_expr}'" if enable_expr else ""

        extra_inputs: list[str] = []
        if blur_box is not None:
            bx, by, bw, bh = blur_box
            pre_chain = ",".join(pre_parts)
            post_chain = ",".join(post_parts)

            if blur_style == "delogo":
                dx = max(2, min(target_w - 34, bx))
                dy = max(2, min(target_h - 34, by))
                dw = max(32, min(bw, target_w - dx - 2))
                dh = max(32, min(bh, target_h - dy - 2))
                video_graph = (
                    f"[0:v]{pre_chain},delogo=x={dx}:y={dy}:w={dw}:h={dh}{enable_opt},"
                    f"{post_chain}[vout]"
                )
            elif blur_style in ("frosted", "feathered"):
                min_dim = min(bw, bh)
                lr = max(2, min(blur_strength, (min_dim // 2) - 1))
                cr = max(1, min(max(1, lr // 2), (min_dim // 4) - 1))
                mask_pgm = rtmp_dir / "blur_mask.pgm"
                _write_feathered_mask_pgm(mask_pgm, bw, bh)
                mask_fps = max(1.0, float(vinfo.get("fps") or 30.0))
                extra_inputs.extend(
                    [
                        "-f", "image2",
                        "-loop", "1",
                        "-framerate", f"{mask_fps:.3f}",
                        "-t", f"{total_dur_sec + 2.0:.2f}",
                        "-i", str(mask_pgm.resolve()),
                    ]
                )

                tint_filter = ""
                if blur_style == "frosted" and blur_tint > 0.01:
                    y_scale = max(0.35, min(1.0, 1.0 - blur_tint))
                    tint_filter = f",lutyuv=y='16+(val-16)*{y_scale:.3f}'"

                video_graph = (
                    f"[0:v]{pre_chain},split=2[vmain][vforblur];"
                    f"[vforblur]crop=w={bw}:h={bh}:x={bx}:y={by},"
                    f"boxblur=luma_radius={lr}:luma_power=2:chroma_radius={cr}:chroma_power=2"
                    f"{tint_filter},format=yuva420p[vba];"
                    f"[3:v]format=gray[vmask];"
                    f"[vba][vmask]alphamerge[vblur];"
                    f"[vmain][vblur]overlay=x={bx}:y={by}:shortest=1{enable_opt},{post_chain}[vout]"
                )
            else:
                # Classic rectangular boxblur
                min_dim = min(bw, bh)
                lr = max(2, min(blur_strength, (min_dim // 2) - 1))
                cr = max(1, min(max(1, lr // 2), (min_dim // 4) - 1))
                video_graph = (
                    f"[0:v]{pre_chain},split=2[vmain][vforblur];"
                    f"[vforblur]crop=w={bw}:h={bh}:x={bx}:y={by},"
                    f"boxblur=luma_radius={lr}:luma_power=2:chroma_radius={cr}:chroma_power=2[vblur];"
                    f"[vmain][vblur]overlay=x={bx}:y={by}{enable_opt},{post_chain}[vout]"
                )
        else:
            full_chain = ",".join(pre_parts + post_parts)
            video_graph = f"[0:v]{full_chain}[vout]"

        filter_complex = (
            f"{video_graph};"
            f"[1:a]aresample=48000,volume={cfg.FINAL_DUB_VOLUME:.2f}[dub];"
            f"[2:a]aresample=48000,volume={cfg.FINAL_BG_VOLUME:.2f}[bg];"
            f"[dub][bg]amix=inputs=2:duration=longest:dropout_transition=2:normalize=0,"
            f"alimiter=limit=0.95[aout]"
        )



        tmp_mp4 = out_mp4.with_name(out_mp4.stem + "_rendering.mp4")

        encoder_profiles: list[tuple[str, list[str], list[str]]] = []
        if use_nvenc:
            nv_pre = ["-hwaccel", "cuda"] if cfg.FINAL_USE_CUDA_HWACCEL else []
            encoder_profiles.append(
                (
                    f"HEVC NVENC Fast-HQ ({cfg.FINAL_HEVC_PRESET} | {target_w}x{target_h} @ {cfg.FINAL_VIDEO_FPS or 'src'}fps | CQ={cfg.FINAL_HEVC_CQ})",
                    nv_pre,
                    [
                        "-c:v", "hevc_nvenc",
                        "-preset", cfg.FINAL_HEVC_PRESET,
                        "-tune", "hq",
                        "-rc", "vbr",
                        "-cq", str(cfg.FINAL_HEVC_CQ),
                        "-b:v", "0",
                        "-spatial-aq", "1",
                        "-rc-lookahead", "16",
                        "-bf", "3",
                        "-tag:v", "hvc1",
                    ],
                )
            )
            encoder_profiles.append(
                (
                    f"HEVC NVENC Safe (p4 | {target_w}x{target_h} @ {cfg.FINAL_VIDEO_FPS or 'src'}fps | CQ={cfg.FINAL_HEVC_CQ})",
                    [],
                    [
                        "-c:v", "hevc_nvenc",
                        "-preset", "p4",
                        "-rc", "vbr",
                        "-cq", str(cfg.FINAL_HEVC_CQ),
                        "-b:v", "0",
                        "-tag:v", "hvc1",
                    ],
                )
            )

        x265_crf = max(18, min(32, cfg.FINAL_HEVC_CQ - 1))
        encoder_profiles.append(
            (
                f"HEVC libx265 CPU ({target_w}x{target_h} @ {cfg.FINAL_VIDEO_FPS or 'src'}fps | CRF={x265_crf})",
                [],
                [
                    "-c:v", "libx265",
                    "-preset", "fast",
                    "-crf", str(x265_crf),
                    "-x265-params", "aq-mode=2:log-level=error",
                    "-tag:v", "hvc1",
                ],
            )
        )

        last_err = ""
        for prof_name, pre_in_args, enc_args in encoder_profiles:
            up_tag = f"Upscale {src_w}x{src_h}->{target_w}x{target_h}" if needs_upscale else f"Native {target_w}x{target_h}"
            sub_tag = "Hardsub=ON" if burn_sub else "Hardsub=OFF"
            dyn_tag = "+Dyn" if enable_expr else ""
            blur_tag = (
                f"CNBlur={blur_style}{dyn_tag}({blur_box[2]}x{blur_box[3]}@{blur_box[0]},{blur_box[1]})"
                if blur_box
                else "CNBlur=OFF"
            )
            print(f"  -> [Final MP4] Rendering {prof_name} | {up_tag} | {blur_tag} | {sub_tag}...")
            cmd = [
                hw.ffmpeg_bin,
                "-hide_banner",
                "-y",
                "-nostats",
                "-progress",
                "pipe:1",
                "-threads",
                str(hw.ffmpeg_threads),
                *pre_in_args,
                "-i",
                str(source_video.resolve()),
                "-i",
                str(dub_wav.resolve()),
                "-i",
                str(bg_wav.resolve()),
                *extra_inputs,
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                *enc_args,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-shortest",
                str(tmp_mp4.resolve()),
            ]
            t_enc0 = time.time()
            rc, err_tail = _run_ffmpeg_with_progress(
                cmd, rtmp_dir, total_dur_sec=total_dur_sec, label="Final MP4"
            )
            if rc == 0 and tmp_mp4.exists() and tmp_mp4.stat().st_size > 1000:
                shutil.move(str(tmp_mp4), str(out_mp4))
                mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
                dt_str = _fmt_mmss(time.time() - t_enc0)
                print(
                    f"  -> [Final MP4 Ready in {dt_str}] {out_mp4.name} "
                    f"({mb:.1f} MB | HEVC {target_w}x{target_h} {cfg.FINAL_VIDEO_FPS or 'src'}fps)"
                )
                return
            last_err = err_tail
            err_preview = (err_tail.splitlines()[-1] if err_tail else "").strip()
            print(f"  -> [Render Retry] {prof_name} failed ({err_preview[:140]}), trying fallback...")

        raise RuntimeError(f"Final MP4 render failed:\n{last_err}")
