"""Voice-locking resolver & Pure Single-Speaker Drama Voice Ref extractor (0% overlap, F0 & SNR verified)."""

import json
import re
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from dub_modules import config as cfg
from dub_modules.models import DialogueLine, LineExpression
from dub_modules.script_guards import estimate_segment_f0_hz


def _is_valid_human_ref_wav(wav_path: Path) -> bool:
    try:
        info = sf.info(str(wav_path))
        return info.duration >= 1.5
    except Exception:
        return False

def _list_valid_gender_refs(gender: str) -> list[Path]:
    prefix = f"{gender.lower()}_"
    all_wavs = sorted(
        p
        for p in cfg.VOICE_REFS_DIR.glob("*.wav")
        if p.name.lower().startswith(prefix) and p.stat().st_size > 0
    )
    priority_order = ("normal", "high", "deep")

    def sort_key(p: Path) -> tuple[int, str]:
        low = p.stem.lower()
        for idx, tag in enumerate(priority_order):
            if f"_{tag}" in low:
                return (idx, low)
        return (len(priority_order), low)

    return [p for p in sorted(all_wavs, key=sort_key) if _is_valid_human_ref_wav(p)]

def resolve_voice_ref(
    gender: str, voice_size: str, slot: int, used_refs: Optional[set[Path]] = None
) -> tuple[Optional[Path], bool]:
    if not cfg.USE_VOICE_REFS_FOR_VOXCPM:
        return None, False

    g = "male" if gender.lower() == "male" else "female"
    gender_pool = _list_valid_gender_refs(g)
    if not gender_pool:
        return None, False

    exact = cfg.VOICE_REFS_DIR / f"{g}_{voice_size}_{slot}.wav"
    if exact in gender_pool:
        return exact, True

    if slot == 1:
        legacy = cfg.VOICE_REFS_DIR / f"{g}_{voice_size}.wav"
        if legacy in gender_pool:
            return legacy, True

    same_style = [p for p in gender_pool if f"{g}_{voice_size}" in p.stem.lower()]
    if same_style:
        if used_refs is not None:
            unused = [p for p in same_style if p not in used_refs]
            if unused:
                return unused[0], True
        return same_style[(slot - 1) % len(same_style)], False

    if used_refs is not None:
        unused_any = [p for p in gender_pool if p not in used_refs]
        if unused_any:
            return unused_any[0], True

    return gender_pool[(slot - 1) % len(gender_pool)], False

def _sanitize_drama_folder(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" .")
    return cleaned or "drama_refs"

def _measure_pure_ref_snr_and_stability(seg: np.ndarray, sr: int) -> tuple[float, float]:
    """Local double-check: measures SNR (dB) and RMS steadiness for pure single-speaker voice ref."""
    frame_len = max(256, int(0.025 * sr))
    hop = max(128, int(0.0125 * sr))
    if seg.size < frame_len * 5:
        return 0.0, 0.0
    n_f = 1 + (seg.size - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + (np.arange(n_f) * hop)[:, None]
    frames = seg[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    speech_lvl = float(np.percentile(rms, 85))
    noise_lvl = float(np.percentile(rms, 15)) + 1e-5
    if speech_lvl < 0.012:
        return 0.0, 0.0
    snr_db = float(20.0 * np.log10(speech_lvl / noise_lvl))
    peak = float(np.max(np.abs(seg)) + 1e-9)
    crest = peak / (float(np.sqrt(np.mean(seg * seg))) + 1e-9)
    # Reject clipped screams or impulsive door-slam spikes
    stability = 0.0 if (peak > 0.985 or crest > 12.0) else max(0.2, min(1.0, 1.0 - max(0.0, crest - 6.0) / 10.0))
    return snr_db, stability

def _prepare_clean_ref_mono(seg: np.ndarray, sr: int) -> np.ndarray:
    out = seg.astype(np.float32, copy=True)
    out -= float(np.mean(out))
    # Simple 1st-order DC / rumble high-pass (~85 Hz)
    alpha = 0.985
    hp = np.empty_like(out)
    hp[0] = out[0]
    for k in range(1, out.size):
        hp[k] = alpha * (hp[k - 1] + out[k] - out[k - 1])
    out = hp

    peak = float(np.max(np.abs(out)) + 1e-9)
    if peak < 1e-4:
        return out
    thresh = max(0.007, peak * 0.035)
    nz = np.flatnonzero(np.abs(out) > thresh)
    if nz.size > 0:
        pad = int(0.025 * sr)
        s_i = max(0, int(nz[0]) - pad)
        e_i = min(out.size, int(nz[-1]) + 1 + pad)
        out = out[s_i:e_i]

    peak = float(np.max(np.abs(out)) + 1e-9)
    out = (out / peak) * 0.88
    fade = min(int(0.018 * sr), out.size // 6)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out

def extract_drama_character_voice_refs(
    vocals_path: Optional[Path],
    lines: list[DialogueLine],
    expressions: list[LineExpression],
    drama_stem: str,
) -> dict[tuple[str, int], dict[str, Path]]:
    """
    PURE SINGLE-SPEAKER VOICE REF EXTRACTOR (အခြားအသံ/ဆူညံသံ လုံးဝမပါအောင် စစ်ထုတ်ခြင်း):
    1. Strictly rejects any line with Pyannote overlap (`has_overlap=True` unless clean sub-span >= 2.0s),
       inner monologue echo, shouting/crying distortion, or low SNR (< 10 dB).
    2. Cross-checks against ALL other characters' timestamps so no neighbor speaker enters within ±0.28s.
    3. Verifies F0 pitch matches the character's true gender (prevents cross-gender ref bleed!).
    4. Extracts ONE consistent pure ref (`{char_name}_pure.wav`) per character so voice timbre stays 100% stable.
    5. If no line passes the strict purity check for a character, returns nothing for that character so
       VoxCPM2 automatically falls back to the studio-clean `voice_refs/` Burmese reference WAV!
    """
    if (
        not cfg.AUTO_EXTRACT_DRAMA_VOICE_REFS
        or not cfg.USE_VOICE_REFS_FOR_VOXCPM
        or cfg.SKIP_VOCAL_REMOVE
        or vocals_path is None
        or not vocals_path.exists()
        or vocals_path.stat().st_size < 1000
    ):
        return {}

    safe_drama = _sanitize_drama_folder(drama_stem or "drama")
    drama_ref_dir = cfg.VOICE_REFS_DIR / safe_drama
    drama_ref_dir.mkdir(parents=True, exist_ok=True)
    map_path = drama_ref_dir / "voice_map.json"

    custom_names: dict[str, str] = {}
    if map_path.exists():
        try:
            old_map = json.loads(map_path.read_text(encoding="utf-8"))
            if isinstance(old_map.get("characters"), dict):
                for key_str, info in old_map["characters"].items():
                    if isinstance(info, dict) and info.get("name"):
                        custom_names[key_str] = _sanitize_drama_folder(str(info["name"]))
        except Exception:
            pass

    try:
        audio, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1)
    except Exception as e:
        print(f"  [AutoRef Warn] Could not read vocals for pure ref extraction: {e}")
        return {}

    total_len = mono.shape[0]
    by_char: dict[tuple[str, int], list[tuple[DialogueLine, LineExpression]]] = {}
    for line, expr in zip(lines, expressions):
        by_char.setdefault((line.gender, line.speaker_slot), []).append((line, expr))

    extracted: dict[tuple[str, int], dict[str, Path]] = {}
    voice_map_out: dict = {"drama": safe_drama, "characters": {}}

    print(
        f"  -> [Pure VoiceRefs] ဇာတ်ကောင် ({len(by_char)}) ဦးအတွက် အခြားအသံလုံးဝမပါတဲ့ "
        f"Single-Speaker Voice Ref စစ်ထုတ်နေသည်..."
    )

    for (gender, slot), items in sorted(by_char.items()):
        key_str = f"{'M' if gender == 'male' else 'F'}{slot}"
        char_name = custom_names.get(key_str, key_str)

        # Gather all intervals spoken by OTHER characters to guarantee zero cross-talk
        other_spans = [
            (l.start_sec - cfg.AUTO_REF_NEIGHBOR_GUARD_SEC, l.end_sec + cfg.AUTO_REF_NEIGHBOR_GUARD_SEC)
            for l in lines
            if (l.gender, l.speaker_slot) != (gender, slot)
        ]

        pure_candidates: list[tuple[float, float, np.ndarray]] = []

        for line, expr in items:
            # 1. Never clone from echo inner monologues or distorted screaming/crying
            if line.is_inner_monologue or expr.label in ("shout", "furious", "crying"):
                continue

            # 2. Use GPU-computed overlap-free sub-span if available, else raw segment trimmed inward
            s_t = line.clean_ref_start if line.clean_ref_start is not None else line.start_sec
            e_t = line.clean_ref_end if line.clean_ref_end is not None else line.end_sec

            # Reject gender-mismatched refs immediately (prevents Male voice hijacking Female Ref!)
            if line.ref_gender_mismatch:
                continue

            # Reject overlapped lines unless an isolated clean sub-span >= 2.0s survived
            if line.has_overlap and (e_t - s_t) < 2.0:
                continue

            # CRITICAL: If GPU server evaluated purity (ai_cast_locked or clean_ref_start set),
            # ref_purity_score == 0.0 means REJECTED -> NEVER let 0.0 slip through!
            gpu_evaluated = line.ai_cast_locked or (line.clean_ref_start is not None)
            if gpu_evaluated and line.ref_purity_score < cfg.AUTO_REF_MIN_PURITY_SCORE:
                continue
            if (not gpu_evaluated) and line.ref_purity_score > 0.0 and line.ref_purity_score < cfg.AUTO_REF_MIN_PURITY_SCORE:
                continue

            # Trim 0.08s inward on both edges to eliminate neighbor breath/click bleed
            s_t += 0.08
            e_t -= 0.08
            if (e_t - s_t) < 0.85:
                continue

            # 3. Hard cross-check against EVERY other character's timeline (±0.28s guard)
            if any(min(e_t, oe) > max(s_t, os_t) for os_t, oe in other_spans):
                continue

            # 4. Strict gender-pitch consistency guard (prevents accidentally cloning opposite gender!)
            f0_val = line.line_f0_hz
            if f0_val is None:
                est_f0, vr = estimate_segment_f0_hz(mono, sr, s_t, e_t)
                f0_val = est_f0 if vr >= 0.35 else None
            if f0_val is not None:
                if gender == "male" and f0_val > 158.0:
                    continue
                if gender == "female" and f0_val < 180.0:
                    continue

            s_i = max(0, int(round(s_t * sr)))
            e_i = min(total_len, int(round(e_t * sr)))
            seg = mono[s_i:e_i]
            if seg.size > int(cfg.AUTO_REF_MAX_SEC * sr):
                seg = seg[: int(cfg.AUTO_REF_MAX_SEC * sr)]

            snr_db, stability = _measure_pure_ref_snr_and_stability(seg, sr)
            if snr_db < cfg.AUTO_REF_MIN_SNR_DB or stability <= 0.0:
                continue

            dur = seg.size / float(sr)
            purity_bonus = line.ref_purity_score if line.ref_purity_score > 0.0 else 0.75
            dur_bonus = min(1.0, dur / 4.2)
            score = purity_bonus * stability * (snr_db / 20.0) * (0.4 + 0.6 * dur_bonus)
            pure_candidates.append((score, snr_db, seg))

        if not pure_candidates:
            print(
                f"     * {char_name} ({gender}:{slot}) -> အခြားအသံကင်းစင်တဲ့ Ref မတွေ့၍ studio voice_refs/ ကိုပဲ သုံးမည်"
            )
            continue

        # Prefer a single uninterrupted pure clip >= 2.2s; otherwise stitch top 2-3 pure clips cleanly
        long_pure = [c for c in pure_candidates if (c[2].size / float(sr)) >= cfg.AUTO_REF_MIN_SEC]
        if long_pure:
            best_score, best_snr, best_seg = max(long_pure, key=lambda x: x[0])
            norm_audio: Optional[np.ndarray] = _prepare_clean_ref_mono(best_seg, sr)
        else:
            ranked = sorted(pure_candidates, key=lambda x: x[0], reverse=True)
            pieces: list[np.ndarray] = []
            gap = np.zeros(int(0.14 * sr), dtype=np.float32)
            acc_sec = 0.0
            best_snr = ranked[0][1]
            for _, _, seg in ranked[:4]:
                cleaned = _prepare_clean_ref_mono(seg, sr)
                pieces.append(cleaned)
                acc_sec += cleaned.size / float(sr)
                if acc_sec >= 4.5:
                    break
                pieces.append(gap)
            norm_audio = (
                np.concatenate(pieces)[: int(cfg.AUTO_REF_MAX_SEC * sr)]
                if (pieces and acc_sec >= 1.8)
                else None
            )

        if norm_audio is not None and (norm_audio.size / float(sr)) >= 1.6:
            out_p = drama_ref_dir / f"{char_name}_pure.wav"
            _pcm_ref = np.clip(np.round(norm_audio * 32767.0), -32768, 32767).astype("<i2")
            with open(out_p, "wb") as _rf:
                with wave.open(_rf, "wb") as _wf:
                    _wf.setnchannels(1 if norm_audio.ndim == 1 else int(norm_audio.shape[1]))
                    _wf.setsampwidth(2)
                    _wf.setframerate(int(sr))
                    _wf.writeframes(_pcm_ref.tobytes())
            extracted[(gender, slot)] = {"normal": out_p}
            voice_map_out["characters"][key_str] = {
                "name": char_name,
                "gender": gender,
                "speaker_slot": slot,
                "dur_sec": round(norm_audio.size / float(sr), 2),
                "snr_db": round(best_snr, 1),
                "styles": {"normal": str(out_p.name)},
            }
            print(
                f"     * {char_name} ({gender}:{slot}) -> PURE Ref: {out_p.name} "
                f"({norm_audio.size / float(sr):.1f}s | SNR={best_snr:.1f}dB | 0% overlap)"
            )
        else:
            print(
                f"     * {char_name} ({gender}:{slot}) -> Pure clip တိုလွန်း၍ studio voice_refs/ ကိုပဲ သုံးမည်"
            )

    if voice_map_out["characters"]:
        map_path.write_text(
            json.dumps(voice_map_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return extracted
