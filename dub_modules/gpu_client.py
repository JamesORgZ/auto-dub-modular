"""HTTP client for the 3060 GPU Server (/health, /free_vram, /transcribe_zh, /analyze_vocals, /tts_voxcpm)."""

import io
import json
import subprocess
import urllib.request
import uuid
from pathlib import Path
from typing import Optional

from auto_hardware import HardwareProfile
from dub_modules import config as cfg


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def check_gpu_server_alive(server_url: str) -> Optional[dict]:
    if not cfg.USE_GPU_SERVER or not server_url.strip():
        return None
    url = server_url.rstrip("/") + "/health"
    try:
        req = urllib.request.Request(url, method="GET")
        with _NO_PROXY_OPENER.open(req, timeout=3.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "ok":
                    return data
    except Exception:
        pass
    return None

def _is_localhost_url(url: str) -> bool:
    low = (url or "").strip().lower()
    return any(h in low for h in ("127.0.0.1", "localhost", "0.0.0.0"))

def request_gpu_server_free_vram(server_url: str, reason: str = "CUDA task") -> None:
    """Single-PC Mode only: frees GPU Server VRAM before local Demucs CUDA or HEVC NVENC render."""
    if not cfg.USE_GPU_SERVER or not _is_localhost_url(server_url):
        return
    url = server_url.rstrip("/") + "/free_vram"
    try:
        req = urllib.request.Request(url, data=b"", method="POST")
        with _NO_PROXY_OPENER.open(req, timeout=15.0) as resp:
            if resp.status == 200:
                print(f"  -> [Single-PC VRAM] Cleared GPU Server VRAM before {reason}.")
    except Exception:
        pass

def _ensure_vocals_16k(
    vocals_wav: Path, work_dir: Path, hw: HardwareProfile
) -> Path:
    vocals_16k = work_dir / "vocals_16k_mono.wav"
    if vocals_16k.exists() and vocals_16k.stat().st_size > 1000:
        return vocals_16k
    subprocess.run(
        [
            hw.ffmpeg_bin,
            "-y",
            "-i",
            str(vocals_wav),
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(vocals_16k),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return vocals_16k

def _ensure_visual_proxy_video(
    video_path: Optional[Path], work_dir: Path, hw: HardwareProfile
) -> Optional[Path]:
    if video_path is None or not video_path.exists():
        return None
    proxy_mp4 = work_dir / "visual_proxy_480p_10fps.mp4"
    if proxy_mp4.exists() and proxy_mp4.stat().st_size > 1000:
        return proxy_mp4
    try:
        subprocess.run(
            [
                hw.ffmpeg_bin,
                "-y",
                "-threads",
                str(hw.ffmpeg_threads),
                "-i",
                str(video_path),
                "-an",
                "-vf",
                "scale=w=480:h=854:force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=10",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "28",
                "-movflags",
                "+faststart",
                str(proxy_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        if proxy_mp4.exists() and proxy_mp4.stat().st_size > 1000:
            return proxy_mp4
    except Exception as e:
        print(f"  [Visual Proxy Warn] {e}")
    return None

def request_local_asr_transcribe(
    server_url: str,
    vocals_wav: Path,
    work_dir: Path,
    hw: HardwareProfile,
    asr_engine: str = "minicpm",
    language: str = cfg.WHISPER_LANGUAGE,
    beam_size: int = cfg.WHISPER_BEAM_SIZE,
    video_path: Optional[Path] = None,
) -> Optional[dict]:
    if not vocals_wav.exists() or vocals_wav.stat().st_size < 1000:
        return None

    vocals_16k = _ensure_vocals_16k(vocals_wav, work_dir, hw)
    req_engine = (asr_engine or "paraformer").strip().lower()
    use_omni = req_engine in ("minicpm", "minicpm_o", "omni")

    proxy_video: Optional[Path] = None
    if use_omni and video_path is not None:
        proxy_video = _ensure_visual_proxy_video(video_path, work_dir, hw)

    url = server_url.rstrip("/") + "/transcribe_zh"
    boundary = f"----AsrBoundary{uuid.uuid4().hex}"
    body = io.BytesIO()

    def add_field(name: str, value: str) -> None:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.write(f"{value}\r\n".encode("utf-8"))

    add_field("language", language)
    add_field("beam_size", str(beam_size))
    add_field("asr_engine", req_engine)
    add_field("hf_token", cfg.HF_TOKEN)

    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(
        b'Content-Disposition: form-data; name="vocals_audio"; filename="vocals_16k.wav"\r\n'
    )
    body.write(b"Content-Type: audio/wav\r\n\r\n")
    body.write(vocals_16k.read_bytes())
    body.write(b"\r\n")

    if proxy_video is not None and proxy_video.exists() and proxy_video.stat().st_size > 1000:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(
            b'Content-Disposition: form-data; name="video_file"; filename="proxy.mp4"\r\n'
        )
        body.write(b"Content-Type: video/mp4\r\n\r\n")
        body.write(proxy_video.read_bytes())
        body.write(b"\r\n")

    body.write(f"--{boundary}--\r\n".encode("utf-8"))

    payload = body.getvalue()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(payload)),
        },
        method="POST",
    )

    timeout_sec = 1500.0 if use_omni else 360.0
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout_sec) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  [ASR Warn] 3060 /transcribe_zh ({req_engine}) failed: {e}")
    return None

def request_local_ai_voice_analysis_raw(
    server_url: str,
    vocals_wav: Path,
    segments_payload: list[dict],
    work_dir: Path,
    hw: HardwareProfile,
    video_path: Optional[Path] = None,
) -> Optional[dict]:
    if not vocals_wav.exists() or vocals_wav.stat().st_size < 1000:
        return None

    vocals_16k = _ensure_vocals_16k(vocals_wav, work_dir, hw)
    proxy_video = (
        _ensure_visual_proxy_video(video_path, work_dir, hw)
        if cfg.DIARIZER_ENGINE != "gemini"
        else None
    )

    seg_json = json.dumps(segments_payload, ensure_ascii=False)
    req_engine = (
        cfg.DIARIZER_ENGINE
        if cfg.DIARIZER_ENGINE in ("minicpm", "pyannote", "campplus")
        else "pyannote"
    )

    url = server_url.rstrip("/") + "/analyze_vocals"
    boundary = f"----AnalyzeBoundary{uuid.uuid4().hex}"
    body = io.BytesIO()

    def add_field(name: str, value: str) -> None:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.write(f"{value}\r\n".encode("utf-8"))

    add_field("segments_json", seg_json)
    add_field("diarizer_engine", req_engine)
    add_field("hf_token", cfg.HF_TOKEN)

    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(
        b'Content-Disposition: form-data; name="vocals_audio"; filename="vocals_16k.wav"\r\n'
    )
    body.write(b"Content-Type: audio/wav\r\n\r\n")
    body.write(vocals_16k.read_bytes())
    body.write(b"\r\n")

    if proxy_video is not None and proxy_video.exists() and proxy_video.stat().st_size > 1000:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(
            b'Content-Disposition: form-data; name="video_file"; filename="proxy.mp4"\r\n'
        )
        body.write(b"Content-Type: video/mp4\r\n\r\n")
        body.write(proxy_video.read_bytes())
        body.write(b"\r\n")

    body.write(f"--{boundary}--\r\n".encode("utf-8"))

    payload = body.getvalue()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(payload)),
        },
        method="POST",
    )

    timeout_sec = 7200.0 if req_engine == "minicpm" else 600.0
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout_sec) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  [Local AI Analyzer Warn] 3060 /analyze_vocals failed: {e}")
    return None

def request_voxcpm_from_gpu_server(
    server_url: str,
    text: str,
    style_hint: str,
    ref_wav: Optional[Path],
    out_wav: Path,
    seed: int = -1,
    use_style_hint: bool = False,
    is_inner_monologue: bool = False,
) -> bool:
    url = server_url.rstrip("/") + "/tts_voxcpm"

    def _build_payload(use_seed: int) -> tuple[bytes, str]:
        boundary = f"----DubBoundary{uuid.uuid4().hex}"
        body = io.BytesIO()

        def add_field(name: str, value: str) -> None:
            body.write(f"--{boundary}\r\n".encode("utf-8"))
            body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
            body.write(f"{value}\r\n".encode("utf-8"))

        add_field("text", text)
        add_field("style_hint", style_hint)
        add_field("cfg_value", str(cfg.VOXCPM_CFG_VALUE))
        add_field("inference_timesteps", str(cfg.VOXCPM_STEPS))
        add_field("seed", str(use_seed))
        add_field("use_style_hint", "true" if use_style_hint else "false")
        add_field("is_inner_monologue", "true" if is_inner_monologue else "false")

        if ref_wav is not None and ref_wav.exists() and ref_wav.stat().st_size > 0:
            body.write(f"--{boundary}\r\n".encode("utf-8"))
            body.write(
                f'Content-Disposition: form-data; name="ref_audio"; filename="{ref_wav.name}"\r\n'.encode(
                    "utf-8"
                )
            )
            body.write(b"Content-Type: audio/wav\r\n\r\n")
            body.write(ref_wav.read_bytes())
            body.write(b"\r\n")

        body.write(f"--{boundary}--\r\n".encode("utf-8"))
        return body.getvalue(), boundary

    for attempt in range(1, 3):
        # 8GB patch (Pip): retry uses a shifted seed so a rambling
        # generation is not repeated identically.
        use_seed = seed if seed < 0 else seed + attempt - 1
        payload, boundary = _build_payload(use_seed)
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(payload)),
            },
            method="POST",
        )
        try:
            # 8GB patch (Pip): 600s - one slow line on a 3060 Ti can
            # take ~7.5 min; 180s made it fall back to Edge-TTS while
            # the server was still generating it.
            with _NO_PROXY_OPENER.open(req, timeout=600.0) as resp:
                if resp.status == 200:
                    out_wav.write_bytes(resp.read())
                    if out_wav.exists() and out_wav.stat().st_size > 100:
                        return True
        except Exception as e:
            print(f"  [GPU Server Error attempt {attempt}/2] {e}")
    return False