"""Demucs vocal removal, expression/acting analysis, VoxCPM2 + Edge-TTS dub builder & Unicode-safe WAV stitcher."""

import asyncio
import hashlib
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Optional

import edge_tts
import numpy as np
import soundfile as sf

from auto_hardware import HardwareProfile
from dub_modules import config as cfg
from dub_modules.gpu_client import (
    request_gpu_server_free_vram,
    request_voxcpm_from_gpu_server,
)
from dub_modules.models import (
    DialogueLine,
    LineExpression,
    burmese_spoken_char_len,
    clamp_rate_pct,
    clean_text_for_tts,
    get_media_duration,
    normalize_emotion_key,
    run_cmd,
)
from dub_modules.script_guards import apply_local_ai_casting_and_acting
from dub_modules.voice_refs import (
    extract_drama_character_voice_refs,
    resolve_voice_ref,
)


def extract_and_remove_vocals(
    video_path: Path,
    work_dir: Path,
    v_cache: Path,
    out_bg_wav: Path,
    hw: HardwareProfile,
    clip_start_sec: Optional[float] = None,
    clip_dur_sec: Optional[float] = None,
) -> tuple[Path, Path]:
    cached_bgm = v_cache / (
        "bgm_original.wav" if cfg.SKIP_VOCAL_REMOVE else "bgm_no_vocals.wav"
    )
    cached_vocals = v_cache / (
        "bgm_original.wav" if cfg.SKIP_VOCAL_REMOVE else "vocals_only.wav"
    )

    if not (
        cached_bgm.exists()
        and cached_bgm.stat().st_size > 0
        and cached_vocals.exists()
        and cached_vocals.stat().st_size > 0
    ):
        raw_audio = work_dir / "original_audio.wav"
        ff_cmd = [hw.ffmpeg_bin, "-y"]
        if clip_start_sec is not None:
            ff_cmd.extend(["-ss", f"{max(0.0, clip_start_sec):.3f}"])
        ff_cmd.extend(["-i", str(video_path)])
        if clip_dur_sec is not None:
            ff_cmd.extend(["-t", f"{max(0.1, clip_dur_sec):.3f}"])
        ff_cmd.extend(
            [
                "-vn",
                "-map",
                "0:a:0",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(raw_audio),
            ]
        )
        run_cmd(ff_cmd, "Extracting audio from video")

        if cfg.SKIP_VOCAL_REMOVE:
            shutil.copyfile(raw_audio, cached_bgm)
        else:
            if hw.demucs_device == "cuda":
                request_gpu_server_free_vram(cfg.GPU_SERVER_URL, reason="Demucs CUDA")
            demucs_out = work_dir / "demucs_out"
            run_cmd(
                [
                    sys.executable,
                    "-m",
                    "demucs",
                    "--two-stems=vocals",
                    "-n",
                    "htdemucs",
                    "-d",
                    hw.demucs_device,
                    *hw.demucs_extra_args,
                    "-o",
                    str(demucs_out),
                    str(raw_audio),
                ],
                f"Removing vocals with Demucs ({hw.demucs_device.upper()})",
            )
            stem_dir = demucs_out / "htdemucs" / "original_audio"
            no_vocals = stem_dir / "no_vocals.wav"
            vocals = stem_dir / "vocals.wav"
            if not no_vocals.exists() or not vocals.exists():
                raise FileNotFoundError(f"Demucs outputs not found in {stem_dir}")
            shutil.copyfile(no_vocals, cached_bgm)
            shutil.copyfile(vocals, cached_vocals)
    else:
        print("  [Cache] Reusing saved BGM & clean Vocals -> skipping Demucs!")

    shutil.copyfile(str(cached_bgm), str(out_bg_wav))
    print(f"  -> Saved BG audio: {out_bg_wav}")
    return cached_bgm, cached_vocals

def create_full_small_video(
    video_path: Path,
    vocals_path: Path,
    v_cache: Path,
    stem: str,
    hw: HardwareProfile,
) -> Path:
    cached_small = v_cache / "full_480p_vocals.mp4"
    easy_copy = cfg.CACHE_DIR / f"{stem}_small.mp4"

    if not (cached_small.exists() and cached_small.stat().st_size > 0):
        temp_small = v_cache / "full_480p_tmp.mp4"
        run_cmd(
            [
                hw.ffmpeg_bin,
                "-y",
                "-threads",
                str(hw.ffmpeg_threads),
                "-i",
                str(video_path),
                "-i",
                str(vocals_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                "scale=w=360:h=640:force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=0.5",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "30",
                "-c:a",
                "aac",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "64k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(temp_small),
            ],
            "Saving lightweight small video into cache",
        )
        shutil.move(str(temp_small), str(cached_small))
    else:
        print("  [Cache] Reusing small video!")

    if not easy_copy.exists() or easy_copy.stat().st_size != cached_small.stat().st_size:
        shutil.copyfile(str(cached_small), str(easy_copy))

    return cached_small

def build_atempo_chain(speed: float) -> str:
    ratio = max(0.5, float(speed))
    parts: list[str] = []
    while ratio > 2.0:
        parts.append("atempo=2.0")
        ratio /= 2.0
    while ratio < 0.5:
        parts.append("atempo=0.5")
        ratio /= 0.5
    parts.append(f"atempo={ratio:.4f}")
    return ",".join(parts)

def trim_edge_silence_stereo(audio: np.ndarray, sr: int) -> np.ndarray:
    if not cfg.TRIM_CLIP_EDGE_SILENCE or audio.shape[0] == 0:
        return audio
    mono = np.mean(audio, axis=1)
    mono = mono - float(np.mean(mono))
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return audio

    thresh = max(0.006, peak * 0.025)
    nz = np.flatnonzero(np.abs(mono) > thresh)
    if nz.size == 0:
        return audio

    pad = int(0.025 * sr)
    s_idx = max(0, int(nz[0]) - pad)
    e_idx = min(audio.shape[0], int(nz[-1]) + 1 + pad)
    return audio[s_idx:e_idx].copy()

def strip_voxcpm_tail_noise(audio: np.ndarray, sr: int) -> np.ndarray:
    if not cfg.ENABLE_VOXCPM_HALLUCINATION_GUARD or audio.shape[0] < int(0.6 * sr):
        return audio
    mono = np.mean(audio, axis=1)
    peak = float(np.max(np.abs(mono)) + 1e-9)
    if peak < 1e-4:
        return audio
    frame_len = max(1, int(0.02 * sr))
    n_f = mono.size // frame_len
    rms = np.sqrt(np.mean(mono[: n_f * frame_len].reshape(n_f, frame_len) ** 2, axis=1))
    active = rms > max(0.008, peak * 0.04)
    if not np.any(active):
        return audio

    islands: list[tuple[int, int]] = []
    in_s, s_i, sil = False, 0, 0
    for idx, is_a in enumerate(active):
        if is_a:
            if not in_s:
                s_i = idx
                in_s = True
            sil = 0
        else:
            if in_s:
                sil += 1
                if sil >= 14:
                    islands.append((s_i, idx - sil + 1))
                    in_s = False
    if in_s:
        islands.append((s_i, int(np.flatnonzero(active)[-1]) + 1))

    while len(islands) >= 2:
        last_s, last_e = islands[-1]
        last_dur = (last_e - last_s) * 0.02
        if last_dur <= 0.35:
            islands.pop()
        else:
            break

    keep_end = min(audio.shape[0], int((islands[-1][1] * 0.02 + 0.03) * sr))
    return audio[:keep_end].copy()

def normalize_clip_loudness(audio: np.ndarray, sr: int) -> np.ndarray:
    if not cfg.NORMALIZE_CLIP_LOUDNESS or audio.shape[0] == 0:
        return audio

    out = audio.astype(np.float32, copy=True)
    out -= np.mean(out, axis=0, keepdims=True)
    mono = np.mean(out, axis=1)
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return out

    gate = max(0.008, peak * 0.06)
    active = mono[np.abs(mono) > gate]
    if active.size < int(0.04 * sr):
        active = mono

    rms = float(np.sqrt(np.mean(active * active))) + 1e-8
    target_rms = 10.0 ** (cfg.TARGET_SPEECH_DBFS / 20.0)
    gain = min(target_rms / rms, cfg.MAX_SPEECH_GAIN_BOOST)
    out *= gain

    knee = 0.76
    ceiling = 0.94
    span = ceiling - knee
    abs_out = np.abs(out)
    over = abs_out > knee
    if np.any(over):
        out[over] = np.sign(out[over]) * (
            knee + span * np.tanh((abs_out[over] - knee) / span)
        )

    fade_len = min(int(0.008 * sr), out.shape[0] // 4)
    if fade_len > 1:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)[:, None]
        out[:fade_len] *= ramp
        out[-fade_len:] *= ramp[::-1]

    return out

def _measure_segment_acoustics(
    seg_mono: np.ndarray, sr: int
) -> Optional[tuple[float, float]]:
    max_n = int(12.0 * sr)
    if seg_mono.size > max_n:
        seg_mono = seg_mono[:max_n]
    if seg_mono.size < int(0.15 * sr):
        return None

    frame_len = max(256, int(0.025 * sr))
    hop = max(128, int(0.0125 * sr))
    n_frames = 1 + (seg_mono.size - frame_len) // hop
    if n_frames <= 0:
        rms = float(np.sqrt(np.mean(seg_mono**2)))
        if rms < 0.005:
            return None
        return 20.0 * float(np.log10(rms + 1e-6)), 1200.0

    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = seg_mono[idx]
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))

    peak_rms = float(np.max(frame_rms))
    if peak_rms < 0.005:
        return None
    active_mask = frame_rms >= max(0.005, peak_rms * 0.25)
    active_rms = frame_rms[active_mask]
    if active_rms.size == 0:
        return None

    eff_rms = float(np.percentile(active_rms, 75))
    db_val = 20.0 * float(np.log10(eff_rms + 1e-6))

    active_frames = frames[active_mask]
    window = np.hanning(frame_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(active_frames * window[None, :], axis=1))
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    spec_sum = np.sum(spec, axis=1) + 1e-8
    centroids = np.sum(spec * freqs[None, :], axis=1) / spec_sum
    med_centroid = float(np.median(centroids))

    return db_val, med_centroid

def analyze_line_expressions(
    vocals_path: Optional[Path], lines: list[DialogueLine]
) -> list[LineExpression]:
    raw_metrics: list[Optional[tuple[float, float]]] = [None] * len(lines)
    char_dbs: dict[tuple[str, int], list[float]] = {}
    all_dbs: list[float] = []

    if (
        cfg.ENABLE_EMOTION_ACTING
        and not cfg.SKIP_VOCAL_REMOVE
        and vocals_path is not None
        and vocals_path.exists()
        and vocals_path.stat().st_size > 0
    ):
        try:
            audio, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            mono = np.mean(audio, axis=1)
            total_len = mono.shape[0]
            for idx, line in enumerate(lines):
                dur = line.end_sec - line.start_sec
                pad = 0.04 if dur > 0.5 else 0.0
                s_idx = max(0, int(round((line.start_sec + pad) * sr)))
                e_idx = min(total_len, int(round((line.end_sec - pad) * sr)))
                m = _measure_segment_acoustics(mono[s_idx:e_idx], sr) if e_idx > s_idx else None
                raw_metrics[idx] = m
                if m is not None:
                    key = (line.gender, line.speaker_slot)
                    char_dbs.setdefault(key, []).append(m[0])
                    all_dbs.append(m[0])
        except Exception:
            pass

    global_db = float(np.median(all_dbs)) if all_dbs else -24.0
    char_base_db: dict[tuple[str, int], float] = {
        k: (float(np.median(v)) if len(v) >= 3 else global_db)
        for k, v in char_dbs.items()
    }

    results: list[LineExpression] = []
    acting_counts: dict[str, int] = {}

    for line, m in zip(lines, raw_metrics):
        key = (line.gender, line.speaker_slot)
        rel_db = (m[0] - char_base_db.get(key, global_db)) if m is not None else 0.0

        emo_key = normalize_emotion_key(line.emotion_tag)
        if not emo_key:
            if rel_db >= 3.8:
                emo_key = "shout"
            elif rel_db >= 1.8:
                emo_key = "urgent"
            elif rel_db <= -5.2:
                emo_key = "whisper"
            elif rel_db <= -2.4:
                emo_key = "soft"
            else:
                emo_key = "normal"

        if emo_key in ("angry", "furious", "shout"):
            p_delta, r_delta, vol_mult, sp_mult = 2, 7, 1.18, 1.06
        elif emo_key in ("sad", "crying"):
            p_delta, r_delta, vol_mult, sp_mult = -2, -5, 0.88, 0.94
        elif emo_key == "whisper":
            p_delta, r_delta, vol_mult, sp_mult = -2, -6, 0.82, 0.93
        elif emo_key == "soft":
            p_delta, r_delta, vol_mult, sp_mult = -1, -3, 0.91, 0.96
        elif emo_key in ("cute", "sweet"):
            p_delta, r_delta, vol_mult, sp_mult = 1, -2, 1.02, 0.97
        elif emo_key in ("panicked", "fearful", "excited", "urgent"):
            p_delta, r_delta, vol_mult, sp_mult = 2, 7, 1.14, 1.05
        else:
            p_delta, r_delta, vol_mult, sp_mult = 0, 0, 1.0, 1.0

        acting_counts[emo_key] = acting_counts.get(emo_key, 0) + 1
        results.append(
            LineExpression(
                rel_db=rel_db,
                pitch_delta=p_delta,
                rate_delta=r_delta,
                vol_gain=vol_mult,
                speed_mult=sp_mult,
                label=emo_key,
            )
        )

    summary = ", ".join(f"{k}:{v}" for k, v in sorted(acting_counts.items()))
    print(f"  -> Acting Performance Map: {summary}")
    return results

def build_voxcpm_emotion_hint(expr: LineExpression) -> tuple[str, bool]:
    if not (cfg.ENABLE_EMOTION_ACTING and cfg.ENABLE_VOXCPM_EMOTION_HINT):
        return "", False
    cue = cfg.SHORT_EMOTION_CUES.get(expr.label, "")
    if not cue:
        return "", False
    return cue, True

def get_character_seed(gender: str, slot: int) -> int:
    raw = f"locked_char:{gender}:{slot}".encode("utf-8")
    return (int.from_bytes(hashlib.md5(raw).digest()[:4], "big") % 900000) + 100000

def apply_gain_envelope(
    audio: np.ndarray,
    clip_gains: list[tuple[int, int, float]],
    sr: int,
) -> np.ndarray:
    out = audio.copy()
    env = np.ones(out.shape[0], dtype=np.float32)
    fade_n = max(1, int(0.03 * sr))

    for s_idx, e_idx, gain in clip_gains:
        s = max(0, min(out.shape[0], s_idx))
        e = max(s, min(out.shape[0], e_idx))
        if e <= s or abs(gain - 1.0) < 0.02:
            continue
        seg_len = e - s
        f = min(fade_n, seg_len // 2)
        if f > 1:
            env[s : s + f] = np.linspace(1.0, gain, f, dtype=np.float32)
            env[s + f : e - f] = gain
            env[e - f : e] = np.linspace(gain, 1.0, f, dtype=np.float32)
        else:
            env[s:e] = gain

    out *= env[:, None]
    np.clip(out, -0.98, 0.98, out=out)
    return out

def get_edge_fallback_params(
    line: DialogueLine,
    expr: LineExpression,
) -> tuple[str, str, str]:
    voice, base_hz, eq_filter = cfg.VOICE_STYLE_MAP.get(
        (line.gender, line.voice_size),
        cfg.VOICE_STYLE_MAP[(line.gender, "normal")],
    )
    expr_hz = expr.pitch_delta if cfg.ENABLE_EMOTION_ACTING else 0
    slot = ((max(1, line.speaker_slot) - 1) % 5) + 1
    offset = cfg.SLOT_PITCH_OFFSET.get(slot, 0)
    final_hz = max(-3, min(3, base_hz + offset + expr_hz))
    return voice, f"{final_hz:+d}Hz", eq_filter

async def _run_edge_tts(
    text: str, voice: str, pitch_str: str, rate_pct: int, out_mp3: Path
) -> bool:
    rate_str = f"{clamp_rate_pct(rate_pct):+d}%"
    for attempt in range(1, 4):
        try:
            communicate = edge_tts.Communicate(
                text=text, voice=voice, pitch=pitch_str, rate=rate_str
            )
            await communicate.save(str(out_mp3))
            return out_mp3.exists() and out_mp3.stat().st_size > 0
        except Exception as e:
            if "NoAudioReceived" in str(e) and attempt >= 2:
                return False
            if attempt == 3:
                raise
            await asyncio.sleep(1.5 * attempt)
    return False

async def synthesize_edge_fallback_line(
    line: DialogueLine,
    target_dur: float,
    max_slot: float,
    out_mp3: Path,
    hw: HardwareProfile,
    expr: LineExpression,
) -> bool:
    text = clean_text_for_tts(line.burmese_text)
    if not text or not re.search(r"[\u1000-\u109F\w]", text):
        return False

    voice, pitch_str, _ = get_edge_fallback_params(line, expr)
    rate_shift = expr.rate_delta if cfg.ENABLE_EMOTION_ACTING else 0
    init_rate = clamp_rate_pct(line.rate_pct + rate_shift)

    if not await _run_edge_tts(text, voice, pitch_str, init_rate, out_mp3):
        return False

    if cfg.AUTO_FIT_TTS_DURATION:
        tts_dur = get_media_duration(out_mp3, hw)
        eff_target = min(max(0.5, target_dur), max_slot)
        current_speed = 1.0 + (init_rate / 100.0)
        new_rate = init_rate

        if eff_target >= 1.2 and tts_dur < eff_target * 0.78 and init_rate > cfg.MIN_RATE_PCT:
            needed_speed = current_speed * (tts_dur / (eff_target * 0.92))
            new_rate = min(clamp_rate_pct(int(round((needed_speed - 1.0) * 100))), init_rate)
        elif tts_dur > max_slot and init_rate < cfg.MAX_RATE_PCT:
            needed_speed = current_speed * (tts_dur / max(0.35, max_slot * 0.96))
            new_rate = max(clamp_rate_pct(int(round((needed_speed - 1.0) * 100))), init_rate)

        if abs(new_rate - init_rate) >= 5:
            await _run_edge_tts(text, voice, pitch_str, new_rate, out_mp3)

    return out_mp3.exists() and out_mp3.stat().st_size > 0

def _assemble_clips_to_canvas(
    valid_entries: list[tuple[int, DialogueLine, LineExpression, Path]],
    work_dir: Path,
    hw: HardwareProfile,
    sr: int,
    apply_eq: bool,
    base_speed: float = 1.0,
) -> np.ndarray:
    stem_clips: dict[tuple[str, int], list[tuple[np.ndarray, int]]] = {}
    stem_gains: dict[tuple[str, int], list[tuple[int, int, float]]] = {}
    global_last_end = -1
    total_samples = sr

    for idx, (orig_i, line, expr, clip_path) in enumerate(valid_entries):
        decoded_wav = work_dir / f"dec_{clip_path.stem}_{orig_i:04d}.wav"
        subprocess.run(
            [
                hw.ffmpeg_bin,
                "-y",
                "-i",
                str(clip_path),
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                "2",
                str(decoded_wav),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        raw_audio, _ = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
        raw_audio = (
            np.repeat(raw_audio, 2, axis=1)
            if raw_audio.shape[1] == 1
            else raw_audio[:, :2]
        )
        trimmed_audio = trim_edge_silence_stereo(raw_audio, sr)
        trimmed_audio = strip_voxcpm_tail_noise(trimmed_audio, sr)
        if trimmed_audio.shape[0] < int(0.05 * sr):
            continue

        trimmed_wav = work_dir / f"trim_{clip_path.stem}_{orig_i:04d}.wav"
        sf.write(str(trimmed_wav), trimmed_audio, sr, subtype="PCM_16")
        clip_dur = trimmed_audio.shape[0] / float(sr)

        start_sample = int(round(max(0.0, line.start_sec) * sr))
        if cfg.ENFORCE_GLOBAL_NON_OVERLAP and global_last_end > start_sample:
            start_sample = global_last_end + int(0.02 * sr)
        eff_start_sec = start_sample / float(sr)

        sub_dur = max(0.35, line.end_sec - eff_start_sec)
        if idx + 1 < len(valid_entries):
            next_start_sec = valid_entries[idx + 1][1].start_sec
            gap_until_next = next_start_sec - eff_start_sec - cfg.GAP_GUARD_SEC
            if gap_until_next >= sub_dur:
                max_slot = min(gap_until_next, sub_dur + cfg.MAX_SPILLOVER_SEC)
            else:
                max_slot = max(0.30, gap_until_next)
            hard_limit_sec = min(
                max(0.35, next_start_sec - eff_start_sec - 0.03),
                sub_dur + cfg.MAX_SPILLOVER_SEC + 0.15,
            )
        else:
            max_slot = sub_dur + cfg.MAX_SPILLOVER_SEC
            hard_limit_sec = sub_dur + 0.45

        key = (line.gender, line.speaker_slot)
        _, _, eq_filter = get_edge_fallback_params(line, expr)

        emo_base_speed = base_speed * (expr.speed_mult if cfg.ENABLE_EMOTION_ACTING else 1.0)
        eff_dur_after_base = clip_dur / max(0.5, emo_base_speed)

        if eff_dur_after_base > max_slot:
            needed_speed = (clip_dur / max(0.25, max_slot)) * 1.03
            speed_cap = cfg.HARD_FIT_MAX_SPEED if cfg.NO_MID_SENTENCE_CUT else cfg.MAX_TTS_SPEED
            applied_speed = min(max(emo_base_speed, needed_speed), speed_cap)
        else:
            applied_speed = emo_base_speed

        if (
            cfg.NO_MID_SENTENCE_CUT
            and cfg.ENFORCE_GLOBAL_NON_OVERLAP
            and hard_limit_sec is not None
            and (clip_dur / max(0.5, applied_speed)) > hard_limit_sec
        ):
            fit_speed = (clip_dur / max(0.25, hard_limit_sec)) * 1.02
            applied_speed = min(max(applied_speed, fit_speed), cfg.HARD_FIT_MAX_SPEED)

        filters: list[str] = []
        if abs(applied_speed - 1.0) > 0.02:
            filters.append(build_atempo_chain(applied_speed))

        if apply_eq and eq_filter and eq_filter != "anull":
            filters.append(eq_filter)
        else:
            filters.append("highpass=f=80")
        af = ",".join(filters)

        fit_wav = work_dir / f"fit_{clip_path.stem}_{orig_i:04d}.wav"
        subprocess.run(
            [
                hw.ffmpeg_bin,
                "-y",
                "-i",
                str(trimmed_wav),
                "-filter:a",
                af,
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                "2",
                str(fit_wav),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        audio, _ = sf.read(str(fit_wav), dtype="float32", always_2d=True)
        audio = np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2]
        audio = normalize_clip_loudness(audio, sr)

        if cfg.ENFORCE_GLOBAL_NON_OVERLAP and hard_limit_sec is not None:
            hard_limit_samples = int(round(hard_limit_sec * sr))
            if not cfg.NO_MID_SENTENCE_CUT:
                if audio.shape[0] > hard_limit_samples and hard_limit_samples > int(0.15 * sr):
                    audio = audio[:hard_limit_samples].copy()
                    fade_out_n = min(int(0.035 * sr), audio.shape[0] // 3)
                    if fade_out_n > 1:
                        ramp = np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)[:, None]
                        audio[-fade_out_n:] *= ramp
            else:
                soft_max_samples = hard_limit_samples + int(0.25 * sr)
                if audio.shape[0] > soft_max_samples and soft_max_samples > int(0.2 * sr):
                    audio = audio[:soft_max_samples].copy()
                    fade_out_n = min(int(0.04 * sr), audio.shape[0] // 3)
                    if fade_out_n > 1:
                        ramp = np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)[:, None]
                        audio[-fade_out_n:] *= ramp

        end_sample = start_sample + audio.shape[0]
        global_last_end = end_sample
        if end_sample > total_samples:
            total_samples = end_sample

        stem_clips.setdefault(key, []).append((audio, start_sample))
        stem_gains.setdefault(key, []).append(
            (
                start_sample,
                end_sample,
                expr.vol_gain if cfg.ENABLE_EMOTION_ACTING else 1.0,
            )
        )

    combined = np.zeros((total_samples, 2), dtype=np.float32)
    for key, clips in stem_clips.items():
        gains = stem_gains.get(key, [])
        stem_canvas = np.zeros((total_samples, 2), dtype=np.float32)
        for audio, start_sample in clips:
            stem_canvas[start_sample : start_sample + audio.shape[0]] += audio
        np.clip(stem_canvas, -1.0, 1.0, out=stem_canvas)
        combined += apply_gain_envelope(stem_canvas, gains, sr)

    knee = 0.82
    ceiling = 0.97
    span = ceiling - knee
    abs_c = np.abs(combined)
    over = abs_c > knee
    if np.any(over):
        combined[over] = np.sign(combined[over]) * (
            knee + span * np.tanh((abs_c[over] - knee) / span)
        )

    return combined

async def build_dub_wav(
    lines: list[DialogueLine],
    work_dir: Path,
    v_cache: Path,
    out_dub_wav: Path,
    hw: HardwareProfile,
    vocals_path: Optional[Path] = None,
    gpu_info: Optional[dict] = None,
    video_path: Optional[Path] = None,
    drama_stem: str = "",
) -> None:
    tts_dir = work_dir / "tts_clips"
    tts_dir.mkdir(exist_ok=True)
    sr = 44100

    await asyncio.to_thread(
        apply_local_ai_casting_and_acting,
        lines,
        vocals_path,
        v_cache,
        work_dir,
        hw,
        gpu_info,
        video_path,
    )

    expressions = analyze_line_expressions(vocals_path, lines)
    drama_char_refs = await asyncio.to_thread(
        extract_drama_character_voice_refs,
        vocals_path,
        lines,
        expressions,
        drama_stem,
    )

    grouped_lines: dict[tuple[str, int], list[DialogueLine]] = {}
    for line in lines:
        key = (line.gender, line.speaker_slot)
        grouped_lines.setdefault(key, []).append(line)

    print(f"  -> Locked Character Cast ({len(grouped_lines)} distinct characters):")
    char_refs: dict[tuple[str, int], tuple[Optional[Path], bool, str]] = {}
    used_refs_by_gender: dict[str, set[Path]] = {"female": set(), "male": set()}

    for key, char_lines in sorted(grouped_lines.items()):
        gender, slot = key
        vs_counts: dict[str, int] = {}
        for cl in char_lines:
            vs_counts[cl.voice_size] = vs_counts.get(cl.voice_size, 0) + 1
        dominant_vsize = max(vs_counts, key=vs_counts.get) if vs_counts else "normal"
        for cl in char_lines:
            cl.voice_size = dominant_vsize  # type: ignore[assignment]

        ref_wav, is_unique = resolve_voice_ref(
            gender, dominant_vsize, slot, used_refs=used_refs_by_gender[gender]
        )
        if ref_wav is not None:
            used_refs_by_gender[gender].add(ref_wav)

        stem_label = f"{gender}_{dominant_vsize}_{slot}"
        if key in drama_char_refs and drama_char_refs[key].get("normal"):
            mode_note = f"PURE Auto-Ref: {drama_char_refs[key]['normal'].name}"
        elif ref_wav:
            mode_note = f"LOCKED Studio Ref: {ref_wav.name}"
        else:
            mode_note = "Burmese LoRA (No Ref found)"
        char_refs[key] = (ref_wav, is_unique, mode_note)
        print(f"     * {stem_label} ({len(char_lines)} lines) -> {mode_note}")

    if gpu_info is not None and cfg.MAIN_DUB_ENGINE == "voxcpm":
        lora_active = bool(gpu_info.get("lora_loaded"))
        lora_tag = "Burmese LoRA ACTIVE" if lora_active else "Base Model"
        print(
            f"  -> Sending {len(lines)} lines to RTX 3060 GPU ({lora_tag} | EmotionHint={cfg.ENABLE_EMOTION_ACTING and cfg.ENABLE_VOXCPM_EMOTION_HINT})..."
        )
        vox_entries: list[tuple[int, DialogueLine, LineExpression, Path]] = []

        for i, (line, expr) in enumerate(zip(lines, expressions)):
            text = clean_text_for_tts(line.burmese_text)
            if not text or not re.search(r"[\u1000-\u109F\w]", text):
                continue

            key = (line.gender, line.speaker_slot)
            auto_styles = drama_char_refs.get(key)
            if auto_styles and auto_styles.get("normal"):
                ref_wav = auto_styles["normal"]
            else:
                ref_wav, _, _ = char_refs[key]

            style_hint, allow_hint = build_voxcpm_emotion_hint(expr)
            char_seed = get_character_seed(line.gender, line.speaker_slot)
            vox_wav = tts_dir / f"vox_{i:04d}.wav"

            ref_lbl = ref_wav.name if ref_wav else "no-ref"
            emo_lbl = expr.label if allow_hint else "plain"
            mono_lbl = " [MONO]" if line.is_inner_monologue else ""
            print(
                f"     [{i+1}/{len(lines)}] ({line.gender}:{line.speaker_slot} | {ref_lbl} | {emo_lbl}){mono_lbl} -> {text[:36]}"
            )
            ok = await asyncio.to_thread(
                request_voxcpm_from_gpu_server,
                cfg.GPU_SERVER_URL,
                text,
                style_hint,
                ref_wav,
                vox_wav,
                char_seed,
                allow_hint,
                line.is_inner_monologue,
            )
            if ok and cfg.ENABLE_VOXCPM_HALLUCINATION_GUARD:
                try:
                    gen_dur = sf.info(str(vox_wav)).duration
                    est_dur = max(1.2, burmese_spoken_char_len(text) / 5.5)
                    if gen_dur > est_dur * 2.4 and gen_dur > 3.2:
                        print(f"     [Hallucination Guard] Line {i+1} too long ({gen_dur:.1f}s vs ~{est_dur:.1f}s) -> retrying clean")
                        retry_wav = tts_dir / f"vox_{i:04d}_retry.wav"
                        ok_r = await asyncio.to_thread(
                            request_voxcpm_from_gpu_server,
                            cfg.GPU_SERVER_URL,
                            text,
                            "",
                            ref_wav,
                            retry_wav,
                            char_seed + 17,
                            False,
                            line.is_inner_monologue,
                        )
                        if ok_r and sf.info(str(retry_wav)).duration < gen_dur:
                            shutil.move(str(retry_wav), str(vox_wav))
                except Exception:
                    pass
            if ok:
                vox_entries.append((i, line, expr, vox_wav))
            else:
                fb_mp3 = tts_dir / f"edge_{i:04d}.mp3"
                target_dur = max(0.5, line.end_sec - line.start_sec)
                max_slot = (
                    max(0.4, lines[i + 1].start_sec - line.start_sec - 0.05)
                    if i + 1 < len(lines)
                    else max(0.4, target_dur + 0.5)
                )
                print(f"     [Fallback] GPU line {i+1} failed -> using Edge-TTS")
                if await synthesize_edge_fallback_line(
                    line, target_dur, max_slot, fb_mp3, hw, expr
                ):
                    vox_entries.append((i, line, expr, fb_mp3))

        if not vox_entries:
            raise RuntimeError("No audio clips generated from VoxCPM2.")

        final_canvas = await asyncio.to_thread(
            _assemble_clips_to_canvas,
            vox_entries,
            work_dir,
            hw,
            sr,
            False,
            cfg.VOXCPM_BASE_SPEED,
        )
        temp_out = work_dir / "burmese_voxcpm_dub_out.wav"
        sf.write(str(temp_out), final_canvas, sr, subtype="PCM_16")
        shutil.copyfile(str(temp_out), str(out_dub_wav))
        print(f"  -> Saved VoxCPM2 Burmese LoRA Dub: {out_dub_wav}")
        return

    print(f"  -> [Offline Fallback] Generating {len(lines)} lines with Edge-TTS...")
    edge_entries: list[tuple[int, DialogueLine, LineExpression, Path]] = []
    for i, (line, expr) in enumerate(zip(lines, expressions)):
        target_dur = max(0.5, line.end_sec - line.start_sec)
        max_slot = (
            max(0.4, lines[i + 1].start_sec - line.start_sec - 0.05)
            if i + 1 < len(lines)
            else max(0.4, target_dur + 0.5)
        )
        mp3_path = tts_dir / f"edge_{i:04d}.mp3"
        if await synthesize_edge_fallback_line(
            line, target_dur, max_slot, mp3_path, hw, expr
        ):
            edge_entries.append((i, line, expr, mp3_path))

    if not edge_entries:
        raise RuntimeError("No TTS audio clips generated.")

    final_canvas = await asyncio.to_thread(
        _assemble_clips_to_canvas,
        edge_entries,
        work_dir,
        hw,
        sr,
        True,
        1.0,
    )
    temp_out = work_dir / "burmese_edge_dub_out.wav"
    sf.write(str(temp_out), final_canvas, sr, subtype="PCM_16")
    shutil.copyfile(str(temp_out), str(out_dub_wav))
    print(f"  -> Saved Edge-TTS Dub: {out_dub_wav}")

def _read_wav_float32_stereo_safe(wav_path: Path) -> tuple[np.ndarray, int]:
    """Unicode-safe WAV reader on Windows (uses Python file handle -> avoids libsndfile path bugs)."""
    try:
        with open(wav_path, "rb") as rf:
            data, file_sr = sf.read(rf, dtype="float32", always_2d=True)
    except Exception:
        with open(wav_path, "rb") as rf:
            with wave.open(rf, "rb") as wf:
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                file_sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        data = arr.reshape(-1, max(1, ch))

    if data.ndim == 1:
        data = data[:, None]
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    else:
        data = data[:, :2]
    return data, int(file_sr)

def stitch_chunk_wavs_streaming(
    chunk_entries: list[tuple[float, float, Path]],
    total_dur_sec: float,
    out_wav: Path,
    sr: int = 44100,
    allow_carry_over: bool = True,
) -> None:
    """
    Sample-accurate, low-RAM, 100% Windows Unicode-safe streaming stitcher for 1-2+ hour videos.
    - Uses Python stdlib `wave` via native UTF-16 `open()` (fixes libsndfile `System error.` on
      Chinese/full-width paths like `第1-999集｜...！！.wav`).
    - Pre-checks free disk space so low-disk failures show an exact GB warning instead of `System error.`.
    - Guarantees 0.000ms cumulative A/V sync drift across all chunks.
    - Preserves brief speech tails spilling across chunk boundaries via overlap-add carry_over.
    """
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    est_bytes = int(round(max(1.0, total_dur_sec) * sr * 4)) + 64 * 1024 * 1024
    try:
        free_bytes = shutil.disk_usage(str(out_wav.parent)).free
        if free_bytes < est_bytes:
            raise RuntimeError(
                f"Disk နေရာမလောက်ပါ! '{out_wav.name}' ဆက်ရန် အနည်းဆုံး "
                f"{est_bytes / (1024**3):.2f} GB လိုအပ်သော်လည်း "
                f"{free_bytes / (1024**3):.2f} GB သာ ကျန်ပါသည်။ "
                "(cache/ သို့မဟုတ် မလိုတဲ့ဖိုင်အဟောင်းများ ရှင်းပြီး ပြန် Run ပါ)"
            )
    except RuntimeError:
        raise
    except Exception:
        pass

    tmp_out = out_wav.with_name(out_wav.stem + "_stitch_tmp.wav")
    if tmp_out.exists():
        try:
            tmp_out.unlink()
        except Exception:
            pass

    carry_over = np.zeros((0, 2), dtype=np.float32)
    write_block = sr * 2  # stream 2 seconds at a time -> low peak RAM & zero libsndfile limits

    try:
        with open(tmp_out, "wb") as raw_f:
            with wave.open(raw_f, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)

                written_samples = 0
                for idx, (c_start, c_end, wav_path) in enumerate(chunk_entries):
                    target_end_sample = int(
                        round((total_dur_sec if idx == len(chunk_entries) - 1 else c_end) * sr)
                    )
                    target_len = max(0, target_end_sample - written_samples)
                    if target_len == 0:
                        continue

                    if wav_path.exists() and wav_path.stat().st_size > 100:
                        data, file_sr = _read_wav_float32_stereo_safe(wav_path)
                        if file_sr != sr and data.shape[0] > 1:
                            new_n = max(1, int(round(data.shape[0] * sr / float(file_sr))))
                            x_old = np.linspace(0.0, 1.0, data.shape[0], dtype=np.float32)
                            x_new = np.linspace(0.0, 1.0, new_n, dtype=np.float32)
                            data = np.stack(
                                [np.interp(x_new, x_old, data[:, ch]) for ch in range(2)], axis=1
                            ).astype(np.float32)
                    else:
                        data = np.zeros((target_len, 2), dtype=np.float32)

                    buf = np.zeros((target_len, 2), dtype=np.float32)
                    copy_n = min(target_len, data.shape[0])
                    if copy_n > 0:
                        buf[:copy_n] += data[:copy_n]

                    if carry_over.shape[0] > 0:
                        co_n = min(target_len, carry_over.shape[0])
                        buf[:co_n] += carry_over[:co_n]
                        carry_over = np.zeros((0, 2), dtype=np.float32)

                    if allow_carry_over and data.shape[0] > target_len and idx < len(chunk_entries) - 1:
                        max_tail = int(1.5 * sr)
                        carry_over = data[target_len : target_len + max_tail].copy()

                    np.clip(buf, -0.98, 0.98, out=buf)
                    for pos in range(0, target_len, write_block):
                        sl = buf[pos : pos + write_block]
                        pcm16 = np.clip(np.round(sl * 32767.0), -32768, 32767).astype("<i2")
                        wf.writeframes(pcm16.tobytes())

                    written_samples += target_len

        shutil.move(str(tmp_out), str(out_wav))
    except Exception:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except Exception:
                pass
        raise
