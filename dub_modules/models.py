"""Data models (DialogueLine, DubbingScript, LineExpression), tag/text parsing, SRT/ASS I/O & common helpers."""

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from auto_hardware import HardwareProfile
from dub_modules import config as cfg


class DialogueLine(BaseModel):
    start_sec: float = Field(default=0.0)
    end_sec: float = Field(default=1.5)
    chinese_text: str = Field(default="")
    gender: Literal["male", "female"] = Field(default="female")
    voice_size: Literal["deep", "normal", "high"] = Field(default="normal")
    rate_pct: int = Field(default=cfg.DEFAULT_RATE_PCT)
    speaker_slot: int = Field(default=1)
    emotion_tag: str = Field(default="")
    is_inner_monologue: bool = Field(default=False)
    ai_cast_locked: bool = Field(default=False)
    # Single-speaker Voice-Ref Purity metadata (from gpu_server.py)
    has_overlap: bool = Field(default=False)
    clean_ref_start: Optional[float] = Field(default=None)
    clean_ref_end: Optional[float] = Field(default=None)
    ref_purity_score: float = Field(default=0.0)
    ref_gender_mismatch: bool = Field(default=False)
    snr_db: float = Field(default=0.0)
    line_f0_hz: Optional[float] = Field(default=None)
    burmese_text: str = Field(...)

class DubbingScript(BaseModel):
    lines: list[DialogueLine]

@dataclass
class LineExpression:
    rel_db: float = 0.0
    pitch_delta: int = 0
    rate_delta: int = 0
    vol_gain: float = 1.0
    speed_mult: float = 1.0
    label: str = "normal"

LEADING_BRACKET_REGEX = re.compile(r"^\s*\[([^\]]+)\]\s*")

LEADING_PAREN_REGEX = re.compile(r"^\s*\(([^)]+)\)\s*")

ANY_BRACKET_TAG = re.compile(r"\[[^\]]*\]")

TIMELINE_REGEX = re.compile(
    r"(?P<start>\d{1,2}(?:[:.]\d{1,2}){1,3}(?:[.,]\d{1,4})?)\s*(?:-->|->|~|—|–|-)\s*(?P<end>\d{1,2}(?:[:.]\d{1,2}){1,3}(?:[.,]\d{1,4})?)"
)

def clamp_rate_pct(val: int) -> int:
    return max(cfg.MIN_RATE_PCT, min(cfg.MAX_RATE_PCT, int(val)))

def parse_speed_token(tok: str) -> Optional[int]:
    t = tok.strip().lower()
    if not t:
        return None
    m_pct = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*%", t)
    if m_pct:
        return clamp_rate_pct(int(round(float(m_pct.group(1)))))
    m_mul = re.fullmatch(r"(\d+\.\d+)\s*x?", t)
    if m_mul:
        return clamp_rate_pct(int(round((float(m_mul.group(1)) - 1.0) * 100)))
    m_int = re.fullmatch(r"([+-]?\d+)", t)
    if m_int:
        return clamp_rate_pct(int(m_int.group(1)))
    if t in ("slow", "နှေး"):
        return 5
    if t in ("fast", "quick", "urgent", "မြန်"):
        return 24
    return None

def is_skip_bgm_marker(text: str) -> bool:
    low = (text or "").strip().lower()
    return any(
        tok in low
        for tok in ("[skip_bgm]", "[skip]", "skip_bgm", "[bgm]", "[music]", "[singing]", "[noise]")
    )

def strip_all_tags(text: str) -> str:
    t = ANY_BRACKET_TAG.sub("", text)
    t = LEADING_PAREN_REGEX.sub("", t)
    return re.sub(r"\s+", " ", t).strip()

def clean_text_for_tts(text: str) -> str:
    if is_skip_bgm_marker(text):
        return ""
    t = strip_all_tags(text)
    t = re.sub(r"[*_#`~\"“”‘’()（）]", "", t)
    t = re.sub(r"…", "...", t)
    t = re.sub(r"—|–", "၊ ", t)
    t = re.sub(r"\.{4,}", "...", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t and not t.endswith("...") and t[-1] not in ("။", "၊", "?", "!", "？", "！"):
        t += "။"
    return t

def burmese_spoken_char_len(text: str) -> int:
    clean = re.sub(r"[\s။၊,\.!\?…\-—–\"“”‘’()（）]+", "", strip_all_tags(text))
    return len(clean)

def normalize_emotion_key(raw_emo: str) -> str:
    low = raw_emo.strip().lower()
    if not low:
        return ""
    for k in cfg.SHORT_EMOTION_CUES:
        if k != "normal" and k in low:
            return k
    if any(w in low for w in ("ဒေါသ", "အော်", "စိတ်ဆိုး")):
        return "angry"
    if any(w in low for w in ("ငို", "ဝမ်းနည်း", "ဆွေး")):
        return "crying"
    if any(w in low for w in ("တိုးတိုး", "ခိုး")):
        return "whisper"
    if any(w in low for w in ("ကြောက်", "ထိတ်")):
        return "fearful"
    if any(w in low for w in ("အံ့ဩ", "လန့်")):
        return "surprised"
    if any(w in low for w in ("လှောင်", "မဲ့")):
        return "mocking"
    if any(w in low for w in ("ချွဲ", "နွဲ့", "ချစ်စရာ", "sajiao", "coquettish")):
        return "cute"
    if any(w in low for w in ("ပျော်", "ရယ်")):
        return "happy"
    return ""

def extract_voice_tag(
    text: str,
) -> tuple[
    Literal["male", "female"],
    Literal["deep", "normal", "high"],
    int,
    int,
    str,
    bool,
    str,
]:
    gender: Literal["male", "female"] = cfg.DEFAULT_MANUAL_GENDER
    voice_size: Literal["deep", "normal", "high"] = "normal"
    speaker_slot: int = 1
    rate_pct: int = cfg.DEFAULT_RATE_PCT
    emotion_tag: str = ""
    is_monologue: bool = False

    if is_skip_bgm_marker(text):
        return gender, voice_size, speaker_slot, rate_pct, emotion_tag, is_monologue, ""

    for _ in range(4):
        m = LEADING_BRACKET_REGEX.match(text)
        if m:
            raw_tag = m.group(1).strip()
            low_tag = raw_tag.lower()
            if any(k in low_tag for k in ("inner", "thought", "mono", "voiceover")):
                is_monologue = True
                text = text[m.end() :]
                continue

            m_compact = re.match(
                r"^([mf])\s*([1-9])(?:\s*[:,\s]\s*(.*))?$", raw_tag, re.IGNORECASE
            )
            if m_compact:
                gender = "male" if m_compact.group(1).lower() == "m" else "female"
                speaker_slot = ((int(m_compact.group(2)) - 1) % 5) + 1
                rest = (m_compact.group(3) or "").strip()
                for tok in re.split(r"[:,\s]+", rest):
                    tok_l = tok.strip().lower()
                    if tok_l in ("deep", "big", "boss", "old", "ကြီး"):
                        voice_size = "deep"
                    elif tok_l in ("high", "small", "child", "boy", "girl", "သေး"):
                        voice_size = "high"
                    elif tok_l in ("inner", "thought", "mono"):
                        is_monologue = True
                    elif tok_l:
                        parsed = parse_speed_token(tok_l)
                        if parsed is not None:
                            rate_pct = parsed
                text = text[m.end() :]
                continue

            tokens = [
                t.strip().lower()
                for t in re.split(r"[:,\s]+", raw_tag)
                if t.strip()
            ]
            if tokens and tokens[0] in ("male", "female", "m", "f", "ကျား", "မ"):
                gender = "male" if tokens[0] in ("male", "m", "ကျား") else "female"
                voice_assigned = False
                slot_assigned = False

                for tok in tokens[1:]:
                    if tok in ("deep", "big", "boss", "old", "ကြီး"):
                        voice_size = "deep"
                        voice_assigned = True
                    elif tok in ("high", "small", "child", "boy", "girl", "သေး"):
                        voice_size = "high"
                        voice_assigned = True
                    elif tok in ("inner", "thought", "mono"):
                        is_monologue = True
                    elif tok in ("normal", "lead", "friend", "ပုံမှန်"):
                        if not voice_assigned:
                            voice_size = "normal"
                            voice_assigned = True
                        else:
                            rate_pct = cfg.DEFAULT_RATE_PCT
                    elif not slot_assigned and re.fullmatch(r"[1-9]", tok):
                        speaker_slot = ((int(tok) - 1) % 5) + 1
                        slot_assigned = True
                    else:
                        parsed = parse_speed_token(tok)
                        if parsed is not None:
                            rate_pct = parsed

                text = text[m.end() :]
                continue

        m_emo = LEADING_PAREN_REGEX.match(text)
        if m_emo:
            emo_raw = m_emo.group(1).strip()
            if any(k in emo_raw.lower() for k in ("inner", "thought", "mono")):
                is_monologue = True
            else:
                emotion_tag = emo_raw
            text = text[m_emo.end() :]
            continue

        break

    return gender, voice_size, speaker_slot, rate_pct, emotion_tag, is_monologue, strip_all_tags(text)

def parse_timestamp_str(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    ts = str(val).strip()
    if re.fullmatch(r"\d+(\.\d+)?", ts):
        return float(ts)

    ms = 0.0
    if "," in ts:
        main_part, ms_part = ts.rsplit(",", 1)
        ms_digits = re.sub(r"\D", "", ms_part)
        if ms_digits:
            ms = float(f"0.{ms_digits}")
        parts = [int(p) for p in re.split(r"[:.]", main_part) if p.strip().isdigit()]
    elif ":" in ts:
        raw_parts = ts.split(":")
        if "." in raw_parts[-1]:
            sec_str, ms_part = raw_parts[-1].split(".", 1)
            ms_digits = re.sub(r"\D", "", ms_part)
            if ms_digits:
                ms = float(f"0.{ms_digits}")
            raw_parts[-1] = sec_str
        parts = [int(p) for p in raw_parts if p.strip().isdigit()]
    else:
        raw_parts = [p for p in ts.split(".") if p.strip().isdigit()]
        if len(raw_parts) >= 4:
            ms = float(f"0.{raw_parts[-1]}")
            parts = [int(p) for p in raw_parts[:-1]]
        else:
            parts = [int(p) for p in raw_parts]

    if len(parts) >= 3:
        return parts[-3] * 3600 + parts[-2] * 60 + parts[-1] + ms
    if len(parts) == 2:
        return parts[0] * 60 + parts[1] + ms
    if len(parts) == 1:
        return parts[0] + ms
    return 0.0

def parse_web_reply_to_lines(raw_text: str) -> list[DialogueLine]:
    text = re.sub(
        r"^```(?:srt|text|markdown|json)?\s*|\s*```$",
        "",
        raw_text.strip(),
        flags=re.IGNORECASE | re.MULTILINE,
    ).strip()
    if not text:
        raise ValueError("Empty reply from Gemini Web.")

    lines_out: list[DialogueLine] = []
    raw_lines = text.splitlines()
    i = 0
    while i < len(raw_lines):
        line_str = raw_lines[i].strip()
        m = TIMELINE_REGEX.search(line_str)
        if m:
            start_s = parse_timestamp_str(m.group("start"))
            end_s = parse_timestamp_str(m.group("end"))
            if end_s <= start_s:
                end_s = start_s + 1.5

            after = line_str[m.end() :].strip(" :|-")
            text_parts = [after] if after else []

            i += 1
            while i < len(raw_lines):
                nxt = raw_lines[i].strip()
                if not nxt:
                    i += 1
                    break
                if TIMELINE_REGEX.search(nxt):
                    break
                if (
                    re.match(r"^\d+(?:\s*\[.*\])?$", nxt)
                    and i + 1 < len(raw_lines)
                    and TIMELINE_REGEX.search(raw_lines[i + 1])
                ):
                    break
                text_parts.append(nxt)
                i += 1

            full_text = " ".join(p for p in text_parts if p).strip()
            if full_text and not is_skip_bgm_marker(full_text):
                gender, voice_size, speaker_slot, rate_pct, emotion_tag, is_mono, clean_text = (
                    extract_voice_tag(full_text)
                )
                if clean_text:
                    lines_out.append(
                        DialogueLine(
                            start_sec=start_s,
                            end_sec=end_s,
                            gender=gender,
                            voice_size=voice_size,
                            rate_pct=rate_pct,
                            speaker_slot=speaker_slot,
                            emotion_tag=emotion_tag,
                            is_inner_monologue=is_mono,
                            burmese_text=clean_text,
                        )
                    )
        else:
            i += 1

    if not lines_out:
        raise ValueError("Could not parse timeline dialogue from Gemini Web reply.")
    return sorted(lines_out, key=lambda x: x.start_sec)

def parse_translated_chunk_locked_to_asr(
    raw_reply: str, chunk_segments: list[dict]
) -> list[DialogueLine]:
    text = re.sub(
        r"^```(?:srt|text|markdown|json)?\s*|\s*```$",
        "",
        raw_reply.strip(),
        flags=re.IGNORECASE | re.MULTILINE,
    ).strip()

    seg_by_idx = {int(s["index"]): s for s in chunk_segments}
    translated_by_idx: dict[int, tuple[str, str, str, int, int, bool, str]] = {}
    skipped_bgm_idxs: set[int] = set()

    raw_lines = text.splitlines()
    i = 0
    while i < len(raw_lines):
        row = raw_lines[i].strip()

        m_time = TIMELINE_REGEX.search(row)
        if m_time:
            blk_idx: Optional[int] = None
            if i > 0:
                m_prev = re.match(r"^(\d+)", raw_lines[i - 1].strip())
                if m_prev:
                    blk_idx = int(m_prev.group(1))

            after = row[m_time.end() :].strip(" :|-")
            parts = [after] if after else []
            i += 1
            while i < len(raw_lines):
                nxt = raw_lines[i].strip()
                if not nxt:
                    i += 1
                    break
                if TIMELINE_REGEX.search(nxt):
                    break
                if (
                    re.match(r"^\d+(?:\s*\[.*\])?$", nxt)
                    and i + 1 < len(raw_lines)
                    and TIMELINE_REGEX.search(raw_lines[i + 1])
                ):
                    break
                parts.append(nxt)
                i += 1

            full_t = " ".join(p for p in parts if p).strip()
            if blk_idx in seg_by_idx:
                if is_skip_bgm_marker(full_t):
                    skipped_bgm_idxs.add(blk_idx)
                elif full_t:
                    g, vs, sl, rp, emo, is_m, clean_t = extract_voice_tag(full_t)
                    if clean_t:
                        translated_by_idx[blk_idx] = (g, vs, emo, sl, rp, is_m, clean_t)
            continue

        m_num = re.match(r"^(\d+)\s*[|.\):]\s*(.+)$", row)
        if m_num:
            cand_idx = int(m_num.group(1))
            if cand_idx in seg_by_idx and "-->" not in m_num.group(2):
                rhs = m_num.group(2).strip()
                if is_skip_bgm_marker(rhs):
                    skipped_bgm_idxs.add(cand_idx)
                else:
                    g, vs, sl, rp, emo, is_m, clean_t = extract_voice_tag(rhs)
                    if clean_t:
                        translated_by_idx[cand_idx] = (g, vs, emo, sl, rp, is_m, clean_t)
        i += 1

    if skipped_bgm_idxs:
        print(f"  -> [BGM/Noise Filter] Gemini skipped {len(skipped_bgm_idxs)} noise/song line(s).")

    def _merge_seg_metadata(
        seg: dict, g: str, vs: str, emo: str, sl: int, rp: int, is_m: bool, clean_t: str
    ) -> DialogueLine:
        ai_locked = bool(seg.get("ai_cast_locked", False))
        actually_used_minicpm = bool(seg.get("used_minicpm", False))
        final_g = g
        final_vs = vs
        final_sl = sl
        final_mono = is_m or bool(seg.get("is_inner_monologue", False))
        final_emo = emo

        if ai_locked:
            seg_g = seg.get("gender")
            seg_sl = seg.get("speaker_slot")
            seg_vs = seg.get("voice_size")

            if actually_used_minicpm:
                if seg_g in ("male", "female"):
                    final_g = seg_g
                if isinstance(seg_sl, int) and 1 <= seg_sl <= 5:
                    final_sl = int(seg_sl)
                if seg_vs in ("deep", "normal", "high"):
                    final_vs = seg_vs
            else:
                f0_conf = bool(seg.get("f0_gender_confident", False))
                if seg_g in ("male", "female") and (cfg.LOCAL_DIARIZER_OVERRIDE_GENDER or f0_conf):
                    final_g = seg_g
                if final_g == seg_g:
                    if isinstance(seg_sl, int) and 1 <= seg_sl <= 5:
                        final_sl = int(seg_sl)
                    if seg_vs in ("deep", "normal", "high"):
                        final_vs = seg_vs
                else:
                    final_vs = "normal"

            seg_emo = str(seg.get("emotion", "")).strip().lower()
            if not final_emo and seg_emo and seg_emo != "neutral":
                final_emo = seg_emo

        return DialogueLine(
            start_sec=float(seg["start_sec"]),
            end_sec=float(seg["end_sec"]),
            chinese_text=str(seg.get("text", "")),
            gender=final_g,  # type: ignore[arg-type]
            voice_size=final_vs,  # type: ignore[arg-type]
            rate_pct=rp,
            speaker_slot=final_sl,
            emotion_tag=final_emo,
            is_inner_monologue=final_mono,
            ai_cast_locked=ai_locked,
            has_overlap=bool(seg.get("has_overlap", False)),
            clean_ref_start=(
                float(seg["clean_ref_start"])
                if seg.get("clean_ref_start") is not None
                else None
            ),
            clean_ref_end=(
                float(seg["clean_ref_end"])
                if seg.get("clean_ref_end") is not None
                else None
            ),
            ref_purity_score=float(seg.get("ref_purity_score", 0.0) or 0.0),
            ref_gender_mismatch=bool(seg.get("ref_gender_mismatch", False)),
            snr_db=float(seg.get("snr_db", 0.0) or 0.0),
            line_f0_hz=(
                float(seg["line_f0_hz"]) if seg.get("line_f0_hz") is not None else None
            ),
            burmese_text=clean_t,
        )

    matched_total = len(translated_by_idx) + len(skipped_bgm_idxs)
    if matched_total >= max(1, int(len(chunk_segments) * 0.6)):
        locked_lines: list[DialogueLine] = []
        for seg in chunk_segments:
            idx = int(seg["index"])
            if idx in skipped_bgm_idxs or idx not in translated_by_idx:
                continue
            g, vs, emo, sl, rp, is_m, clean_t = translated_by_idx[idx]
            locked_lines.append(_merge_seg_metadata(seg, g, vs, emo, sl, rp, is_m, clean_t))
        return locked_lines

    parsed = parse_web_reply_to_lines(raw_reply)
    if len(parsed) == len(chunk_segments):
        merged_fallback: list[DialogueLine] = []
        for line, seg in zip(parsed, chunk_segments):
            merged_fallback.append(
                _merge_seg_metadata(
                    seg,
                    line.gender,
                    line.voice_size,
                    line.emotion_tag,
                    line.speaker_slot,
                    line.rate_pct,
                    line.is_inner_monologue,
                    line.burmese_text,
                )
            )
        return merged_fallback
    return parsed

def get_video_cache_dir(video_path: Path) -> Path:
    sig = f"{video_path.name}_{video_path.stat().st_size}".encode("utf-8")
    v_cache = cfg.CACHE_DIR / hashlib.md5(sig).hexdigest()[:12]
    v_cache.mkdir(parents=True, exist_ok=True)
    return v_cache

def run_cmd(cmd: list[str], desc: str) -> None:
    print(f"  -> {desc}...")
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        err_tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"Command failed ({desc}):\n{err_tail}")

def get_media_duration(file_path: Path, hw: HardwareProfile) -> float:
    out = subprocess.check_output(
        [
            hw.ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        text=True,
        encoding="utf-8",
        errors="replace",
    ).strip()
    return float(out)

def format_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"

def save_asr_zh_srt(segments: list[dict], srt_path: Path) -> None:
    blocks = []
    for seg in segments:
        idx = int(seg["index"])
        t_s = format_srt_time(float(seg["start_sec"]))
        t_e = format_srt_time(float(seg["end_sec"]))
        txt = str(seg.get("text", "")).strip()
        if txt:
            blocks.append(f"{idx}\n{t_s} --> {t_e}\n{txt}\n")
    srt_path.write_text("\n".join(blocks), encoding="utf-8")

def save_clean_srt(lines: list[DialogueLine], srt_path: Path) -> None:
    blocks = []
    idx = 0
    for line in lines:
        clean_txt = strip_all_tags(line.burmese_text)
        if not clean_txt or is_skip_bgm_marker(clean_txt):
            continue
        idx += 1
        blocks.append(
            f"{idx}\n{format_srt_time(line.start_sec)} --> {format_srt_time(line.end_sec)}\n{clean_txt}\n"
        )
    srt_path.write_text("\n".join(blocks), encoding="utf-8")

def format_ass_time(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    hrs, rem = divmod(cs, 360_000)
    mins, rem = divmod(rem, 6_000)
    secs, centis = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"

def save_neon_high_ass(
    lines: list[DialogueLine],
    ass_path: Path,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    margin_v_override: Optional[int] = None,
    font_size_override: Optional[int] = None,
) -> None:
    is_landscape = play_res_x > play_res_y
    font_size = (
        int(font_size_override)
        if font_size_override is not None and int(font_size_override) > 0
        else (cfg.SUBTITLE_FONT_SIZE_LANDSCAPE if is_landscape else cfg.SUBTITLE_FONT_SIZE_PORTRAIT)
    )
    margin_v = (
        int(margin_v_override)
        if margin_v_override is not None
        else max(24, (cfg.SUBTITLE_LANDSCAPE_MARGIN_V if is_landscape else cfg.SUBTITLE_HIGH_MARGIN_V) + cfg.SUBTITLE_MARGIN_V_OFFSET)
    )
    margin_lr = 70 if is_landscape else 45
    blur_tag = f"{{\\blur{cfg.SUBTITLE_NEON_BLUR}}}" if cfg.SUBTITLE_NEON_BLUR > 0 else ""
    header = f"""[Script Info]
Title: Neon High Burmese Subtitles
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: NeonHigh,Pyidaungsu,{font_size},&H00FFFFFF,&H000000FF,{cfg.NEON_GLOW_COLOR},&H60000000,-1,0,0,0,100,100,0,0,1,4.0,1.8,2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for line in lines:
        clean_txt = strip_all_tags(line.burmese_text)
        if not clean_txt or is_skip_bgm_marker(clean_txt):
            continue
        safe_txt = clean_txt.replace("{", "(").replace("}", ")").replace("\n", r"\N")
        start_t = format_ass_time(line.start_sec)
        end_t = format_ass_time(line.end_sec)
        events.append(
            f"Dialogue: 0,{start_t},{end_t},NeonHigh,,0,0,0,,{blur_tag}{safe_txt}"
        )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")

def save_script_cache(lines: list[DialogueLine], json_path: Path) -> None:
    json_path.write_text(
        json.dumps(
            DubbingScript(lines=lines).model_dump(), ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

def load_lines_from_srt_file(srt_path: Path) -> list[DialogueLine]:
    """Parses an existing output .srt back into DialogueLine list (for Resume ASS rebuild + Dynamic Blur)."""
    if not srt_path.exists() or srt_path.stat().st_size < 10:
        return []
    try:
        raw = srt_path.read_text(encoding="utf-8-sig", errors="replace")
        return parse_web_reply_to_lines(raw)
    except Exception:
        return []
