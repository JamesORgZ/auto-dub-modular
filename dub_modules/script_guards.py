"""ASR cleanup, ghost-noise filtering, vocal timestamp tightening, same-speaker clause merging & GPU Director casting."""

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from auto_hardware import HardwareProfile
from dub_modules import config as cfg
from dub_modules.gpu_client import request_local_ai_voice_analysis_raw
from dub_modules.models import (
    DialogueLine,
    burmese_spoken_char_len,
    strip_all_tags,
)


_GHOST_FILLER_CHARS = {"嗯", "啊", "呃", "哦", "诶", "唉", "唔", "哎", "呵", "哈"}

_PROTECTED_SHORT_WORDS = {
    "爸", "妈", "哥", "姐", "弟", "妹", "爷", "奶", "叔", "姨", "爹", "娘",
    "喂", "好", "是", "不", "别", "走", "来", "看", "等", "滚", "行", "对",
    "爸爸", "妈妈", "哥哥", "姐姐", "弟弟", "妹妹", "爷爷", "奶奶", "叔叔", "阿姨",
    "好的", "是的", "不是", "不要", "别走", "等等", "来了", "快走", "闭嘴",
}

_ZH_SENT_END_PUNCT = ("。", "！", "？", "!", "?")

_ZH_DANGLING_TAILS = (
    "的", "了", "着", "把", "被", "给", "跟", "和", "对", "向", "在", "从", "比",
    "就", "才", "还", "也", "都", "要", "想", "会", "能", "而", "但", "可", "却",
    "因为", "所以", "但是", "不过", "虽然", "如果", "要是", "只要", "除非",
    "而且", "并且", "或者", "然后", "可是", "其实", "结果", "毕竟", "既然",
)

def _zh_clean_len(txt: str) -> int:
    return len(re.sub(r"[，。！？、；：,\.!?\s…\"“”‘’]+", "", txt or ""))

def _is_incomplete_zh_clause(txt: str) -> bool:
    t = (txt or "").strip()
    if not t:
        return False
    if not t.endswith(_ZH_SENT_END_PUNCT):
        return True
    no_punc = re.sub(r"[，。！？、；：,\.!?\s…\"“”‘’]+$", "", t)
    return any(no_punc.endswith(tail) for tail in _ZH_DANGLING_TAILS)

def _same_speaker_segments(a: dict, b: dict) -> bool:
    """Returns True ONLY when both segments are AI-verified to belong to the exact same speaker."""
    if not (bool(a.get("ai_cast_locked")) and bool(b.get("ai_cast_locked"))):
        return False
    if bool(a.get("is_inner_monologue", False)) != bool(b.get("is_inner_monologue", False)):
        return False

    lbl_a = str(a.get("speaker_label", "")).strip().upper()
    lbl_b = str(b.get("speaker_label", "")).strip().upper()
    if lbl_a and lbl_b:
        if lbl_a != lbl_b:
            return False
    else:
        if (a.get("gender"), a.get("speaker_slot")) != (b.get("gender"), b.get("speaker_slot")):
            return False

    # Acoustic F0 sanity guard: never merge across male/female pitch boundary!
    f0_a = a.get("line_f0_hz")
    f0_b = b.get("line_f0_hz")
    if f0_a is not None and f0_b is not None:
        fa, fb = float(f0_a), float(f0_b)
        if (fa <= 152.0 and fb >= 188.0) or (fa >= 188.0 and fb <= 152.0):
            return False
    return True

def merge_same_speaker_incomplete_clauses(zh_segments: list[dict]) -> list[dict]:
    """
    လူတူ (F1+F1 / M1+M1) စကားတစ်ဝက်ပြတ်နေတဲ့ တရုတ်စာကြောင်း ၂ ကြောင်းကို
    Gemini ဘာသာမပြန်ခင် ၁ ကြောင်းတည်း ပြန်ပေါင်းပေးခြင်း (တရုတ် SVO -> မြန်မာ SOV အဓိပ္ပာယ်အပြည့်ထွက်စေရန်)။
    လူမတူရင် (M1 vs F1 / F1 vs F2) ဘယ်တော့မှ မပေါင်းပါ။
    """
    if not cfg.MERGE_SAME_SPEAKER_CLAUSES or len(zh_segments) <= 1:
        return zh_segments

    merged: list[dict] = [dict(zh_segments[0])]
    merge_count = 0

    for nxt_raw in zh_segments[1:]:
        cur = merged[-1]
        nxt = dict(nxt_raw)

        if not _same_speaker_segments(cur, nxt):
            merged.append(nxt)
            continue

        gap = float(nxt["start_sec"]) - float(cur["end_sec"])
        comb_dur = float(nxt["end_sec"]) - float(cur["start_sec"])
        cur_txt = str(cur.get("text", "")).strip()
        nxt_txt = str(nxt.get("text", "")).strip()
        cur_len = _zh_clean_len(cur_txt)
        nxt_len = _zh_clean_len(nxt_txt)

        if (
            gap < -0.15
            or comb_dur > cfg.SAME_SPEAKER_MERGE_MAX_DUR_SEC
            or (cur_len + nxt_len) > cfg.SAME_SPEAKER_MERGE_MAX_ZH_CHARS
        ):
            merged.append(nxt)
            continue

        incomplete = _is_incomplete_zh_clause(cur_txt)
        short_vocative_lead = (
            cur_len <= 4
            and not cur_txt.endswith(("？", "?", "！", "!"))
            and gap <= 0.35
        )
        short_tail_continuation = (
            nxt_len <= 4
            and not cur_txt.endswith(_ZH_SENT_END_PUNCT)
            and gap <= cfg.SAME_SPEAKER_MERGE_MAX_GAP_SEC
        )

        should_merge = (
            (incomplete and gap <= cfg.SAME_SPEAKER_MERGE_MAX_GAP_SEC)
            or short_vocative_lead
            or short_tail_continuation
        )

        if not should_merge:
            merged.append(nxt)
            continue

        # Join Chinese text naturally (replace false period on short vocative with comma)
        if short_vocative_lead and cur_txt.endswith("。"):
            joined_txt = cur_txt[:-1] + "，" + nxt_txt
        elif cur_txt and cur_txt[-1] in ("，", "、", "；", ",", "…", "。", "！", "？", "!", "?"):
            joined_txt = cur_txt + nxt_txt
        else:
            joined_txt = (cur_txt + "，" + nxt_txt) if gap >= 0.12 else (cur_txt + nxt_txt)

        cur["text"] = joined_txt.strip()
        cur["end_sec"] = round(max(float(cur["end_sec"]), float(nxt["end_sec"])), 3)

        # Keep the cleanest single-speaker Voice-Ref sub-span metadata between cur and nxt
        p_cur = float(cur.get("ref_purity_score", 0.0) or 0.0)
        p_nxt = float(nxt.get("ref_purity_score", 0.0) or 0.0)
        if p_nxt > p_cur:
            cur["ref_purity_score"] = p_nxt
            cur["clean_ref_start"] = nxt.get("clean_ref_start")
            cur["clean_ref_end"] = nxt.get("clean_ref_end")
            cur["snr_db"] = nxt.get("snr_db", cur.get("snr_db", 0.0))
            cur["line_f0_hz"] = nxt.get("line_f0_hz", cur.get("line_f0_hz"))
            cur["ref_gender_mismatch"] = bool(nxt.get("ref_gender_mismatch", False))
        elif p_cur == 0.0 and p_nxt == 0.0:
            cur["ref_gender_mismatch"] = bool(
                cur.get("ref_gender_mismatch", False) or nxt.get("ref_gender_mismatch", False)
            )
        cur["has_overlap"] = bool(cur.get("has_overlap", False) or nxt.get("has_overlap", False))

        # Preserve non-NEUTRAL emotion if cur was neutral
        cur_emo = str(cur.get("emotion", "NEUTRAL")).upper()
        nxt_emo = str(nxt.get("emotion", "NEUTRAL")).upper()
        if cur_emo == "NEUTRAL" and nxt_emo != "NEUTRAL":
            cur["emotion"] = nxt_emo

        merge_count += 1

    for idx, seg in enumerate(merged, start=1):
        seg["index"] = idx

    if merge_count > 0:
        print(
            f"  -> [Same-Speaker Clause Merge] လူတူ ဝါကျတစ်ဝက်ပြတ်နေသော ({merge_count}) နေရာကို "
            f"အဓိပ္ပာယ်ပြည့်အောင် ပြန်ပေါင်းပြီးပါပြီ ({len(zh_segments)} -> {len(merged)} lines)!"
        )
    return merged

def filter_ghost_noise_segments(
    zh_segments: list[dict], vocals_path: Optional[Path]
) -> list[dict]:
    """ခြေသံ/တံခါးသံကို ASR က '嗯/啊' (0.35s အောက်) မှားဖမ်းမိတဲ့ အမှိုက်လိုင်းများ ရှင်းထုတ်ခြင်း (爸/妈 စတဲ့ ခေါ်သံများကို မဖျက်ပါ)"""
    if not cfg.FILTER_GHOST_NOISE_SEGMENTS or not zh_segments:
        return zh_segments

    vocals_mono: Optional[np.ndarray] = None
    sr = 16000
    if vocals_path is not None and vocals_path.exists() and vocals_path.stat().st_size > 1000:
        try:
            aud, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            vocals_mono = np.mean(aud, axis=1)
        except Exception:
            vocals_mono = None

    kept: list[dict] = []
    dropped = 0
    for i, seg in enumerate(zh_segments):
        s_t = float(seg["start_sec"])
        e_t = float(seg["end_sec"])
        dur = e_t - s_t
        txt_clean = re.sub(r"[，。！？、；：,\.!?\s…\"“”‘’]+", "", str(seg.get("text", "")))

        if not txt_clean:
            dropped += 1
            continue

        # Never drop real short kinship calls or essential 1-2 char words (爸, 妈, 哥, 姐, 走, 等...)
        if txt_clean in _PROTECTED_SHORT_WORDS:
            kept.append(dict(seg))
            continue

        is_single_filler = len(txt_clean) == 1 and txt_clean in _GHOST_FILLER_CHARS
        gap_next = (
            float(zh_segments[i + 1]["start_sec"]) - e_t
            if i + 1 < len(zh_segments)
            else 99.0
        )
        gap_prev = s_t - float(zh_segments[i - 1]["end_sec"]) if i > 0 else 99.0

        rms_val = 1.0
        if vocals_mono is not None:
            i0 = max(0, int(round(s_t * sr)))
            i1 = min(vocals_mono.shape[0], int(round(e_t * sr)))
            if i1 > i0:
                clip = vocals_mono[i0:i1]
                rms_val = float(np.sqrt(np.mean(clip * clip)) + 1e-9)

        # Drop isolated ultra-short intro/mid ghost blip (e.g. footsteps at 00:00.53 -> "嗯")
        if is_single_filler and dur <= 0.40 and (
            rms_val < 0.028 or (s_t < 1.2 and gap_next > 2.0) or (gap_prev > 2.5 and gap_next > 2.5)
        ):
            dropped += 1
            continue

        if dur < 0.30 and rms_val < 0.014:
            dropped += 1
            continue

        kept.append(dict(seg))

    if dropped:
        for idx, seg in enumerate(kept, start=1):
            seg["index"] = idx
        print(f"  -> [Ghost Noise Guard] ခြေသံ/အမှိုက် ASR ({dropped}) ကြောင်း ဖယ်ရှားပြီးပါပြီ!")
    return kept

def apply_vocative_gender_guard(lines: list[DialogueLine]) -> None:
    """
    'မိန်းမ' (老婆) လို့ လှမ်းခေါ်နေတဲ့ အဖေ/ခင်ပွန်းလိုင်းကို မိန်းကလေးအသံ မဖြစ်စေဖို့
    (သို့) 'ယောက်ျား' (老公) လို့ ခေါ်နေတာကို ယောက်ျားလေးအသံ မဖြစ်စေဖို့ စစ်ပြင်ပေးခြင်း။
    """
    fixed = 0
    for line in lines:
        zh = (line.chinese_text or "").strip()
        my = strip_all_tags(line.burmese_text)
        short_call = len(re.sub(r"[\s，。！？、,.!?]+", "", zh)) <= 6 or burmese_spoken_char_len(my) <= 10

        calls_wife = (
            bool(re.match(r"^[喂哎唉]?\s*老婆[，。！？,!?\s]*$", zh))
            or (short_call and ("老婆" in zh or my.startswith("မိန်းမ")))
        )
        calls_husband = (
            bool(re.match(r"^[喂哎唉]?\s*老公[，。！？,!?\s]*$", zh))
            or (short_call and ("老公" in zh or my.startswith("ယောက်ျား")))
        )

        if calls_wife and line.gender == "female":
            line.gender = "male"
            line.speaker_slot = 2 if any(l.gender == "male" and l.speaker_slot == 1 for l in lines) else 1
            fixed += 1
        elif calls_husband and line.gender == "male":
            line.gender = "female"
            line.speaker_slot = 2 if any(l.gender == "female" and l.speaker_slot == 1 for l in lines) else 1
            fixed += 1

    if fixed:
        print(f"  -> [Vocative Gender Guard] ခေါ်ဝေါ်ပုံ (မိန်းမ/ယောက်ျား) ကြည့်ပြီး ကျား/မ ({fixed}) ကြောင်း ပြန်တည့်ပြီးပါပြီ!")

def estimate_segment_f0_hz(
    mono: np.ndarray, sr: int, start_sec: float, end_sec: float
) -> tuple[Optional[float], float]:
    s_i = max(0, int(round(start_sec * sr)))
    e_i = min(mono.shape[0], int(round(end_sec * sr)))
    seg = mono[s_i:e_i]
    if seg.size < int(0.35 * sr):
        return None, 0.0

    frame_len = max(512, int(0.04 * sr))
    hop = max(256, int(0.02 * sr))
    min_lag = max(1, int(sr / 340.0))
    max_lag = min(frame_len - 1, int(sr / 75.0))
    if max_lag <= min_lag or seg.size < frame_len:
        return None, 0.0

    f0_vals: list[float] = []
    total_frames = 0
    for pos in range(0, seg.size - frame_len, hop):
        frame = seg[pos : pos + frame_len]
        frame = frame - float(np.mean(frame))
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.012:
            continue
        total_frames += 1
        n_fft = 1 << (frame_len * 2 - 1).bit_length()
        spec = np.fft.rfft(frame, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:frame_len]
        if acf[0] <= 1e-9:
            continue
        acf_norm = acf / acf[0]
        window = acf_norm[min_lag:max_lag]
        best_rel = int(np.argmax(window))
        peak_val = float(window[best_rel])
        if peak_val >= 0.45:
            lag = min_lag + best_rel
            f0_vals.append(float(sr) / float(lag))

    if total_frames == 0 or len(f0_vals) < 3:
        return None, 0.0
    voiced_ratio = len(f0_vals) / float(total_frames)
    return float(np.median(f0_vals)), voiced_ratio

def tighten_asr_segments_on_vocals(
    zh_segments: list[dict], vocals_path: Optional[Path]
) -> list[dict]:
    if (
        not cfg.TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS
        or not zh_segments
        or vocals_path is None
        or not vocals_path.exists()
        or vocals_path.stat().st_size < 1000
    ):
        return zh_segments

    try:
        audio, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1)
    except Exception as e:
        print(f"  [Timing Tighten Warn] Could not read vocals: {e}")
        return zh_segments

    total_len = mono.shape[0]
    frame_sec = 0.04
    frame_len = max(1, int(frame_sec * sr))
    adjusted_cnt = 0
    out_segs: list[dict] = []

    for seg in zh_segments:
        s_orig = float(seg["start_sec"])
        e_orig = float(seg["end_sec"])
        zh_txt = str(seg.get("text", "")).strip()
        dur_orig = e_orig - s_orig

        s_new, e_new = s_orig, e_orig
        i0 = max(0, int(round(s_orig * sr)))
        i1 = min(total_len, int(round(e_orig * sr)))

        if i1 - i0 >= frame_len * 4:
            chunk = mono[i0:i1]
            n_f = chunk.size // frame_len
            frames = chunk[: n_f * frame_len].reshape(n_f, frame_len)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            peak_rms = float(np.max(rms))

            if peak_rms >= 0.008:
                thresh = max(0.010, peak_rms * 0.18)
                active = np.flatnonzero(rms >= thresh)
                if active.size > 0:
                    islands: list[tuple[int, int, float]] = []
                    cur_s = int(active[0])
                    prev_a = int(active[0])
                    for a in active[1:]:
                        a_int = int(a)
                        if (a_int - prev_a) * frame_sec > 1.2:
                            e_energy = float(np.sum(rms[cur_s : prev_a + 1]))
                            islands.append((cur_s, prev_a + 1, e_energy))
                            cur_s = a_int
                        prev_a = a_int
                    islands.append((cur_s, prev_a + 1, float(np.sum(rms[cur_s : prev_a + 1]))))

                    zh_chars = len(re.sub(r"[\s，。！？、…,.!?]+", "", zh_txt))
                    expected_max_dur = max(1.6, (zh_chars / 2.6) + 1.4)

                    if len(islands) > 1 and dur_orig > expected_max_dur + 1.5:
                        max_e = max(isl[2] for isl in islands)
                        strong = [isl for isl in islands if isl[2] >= max_e * 0.22]
                        if strong:
                            first_f = strong[0][0]
                            last_f = strong[-1][1]
                        else:
                            first_f, last_f = islands[0][0], islands[-1][1]
                    else:
                        first_f = int(active[0])
                        last_f = int(active[-1]) + 1

                    pad_s = 0.08
                    pad_e = 0.14
                    cand_s = max(s_orig, s_orig + first_f * frame_sec - pad_s)
                    cand_e = min(e_orig, s_orig + last_f * frame_sec + pad_e)

                    if (cand_e - cand_s) > expected_max_dur + 2.5 and zh_chars <= 16:
                        best_isl = max(islands, key=lambda x: x[2])
                        cand_s = max(s_orig, s_orig + best_isl[0] * frame_sec - pad_s)
                        cand_e = min(e_orig, s_orig + best_isl[1] * frame_sec + pad_e)

                    if cand_e - cand_s >= 0.35:
                        s_new = round(cand_s, 3)
                        e_new = round(cand_e, 3)

        if abs(s_new - s_orig) >= 0.35 or abs(e_new - e_orig) >= 0.35:
            adjusted_cnt += 1

        seg_copy = dict(seg)
        seg_copy["start_sec"] = s_new
        seg_copy["end_sec"] = e_new
        out_segs.append(seg_copy)

    out_segs.sort(key=lambda x: float(x["start_sec"]))
    for i, seg in enumerate(out_segs):
        seg["index"] = i + 1
        if i + 1 < len(out_segs):
            nxt_s = float(out_segs[i + 1]["start_sec"])
            if float(seg["end_sec"]) > nxt_s:
                seg["end_sec"] = round(max(float(seg["start_sec"]) + 0.25, nxt_s - 0.02), 3)

    if adjusted_cnt > 0:
        print(f"  -> [Timing Tighten] {adjusted_cnt}/{len(out_segs)} ကြောင်းရဲ့ အသံတိတ်အပို Timing တွေကို တိတိကျကျ ဖြတ်ညှိပြီးပါပြီ!")
    return out_segs

def deduplicate_dialogue_lines(lines: list[DialogueLine]) -> list[DialogueLine]:
    if not cfg.DEDUPLICATE_ADJACENT_LINES or len(lines) < 2:
        return lines
    cleaned: list[DialogueLine] = [lines[0]]
    removed = 0
    for line in lines[1:]:
        prev = cleaned[-1]
        cur_t = re.sub(r"[\s။၊,.!?…]+", "", strip_all_tags(line.burmese_text))
        prev_t = re.sub(r"[\s။၊,.!?…]+", "", strip_all_tags(prev.burmese_text))
        gap = line.start_sec - prev.end_sec
        if (
            cur_t
            and gap <= 0.6
            and (cur_t == prev_t or (len(cur_t) <= 14 and prev_t.endswith(cur_t)))
        ):
            removed += 1
            continue
        cleaned.append(line)
    if removed:
        print(f"  -> [Dedupe] ထပ်နေသော စာကြောင်း ({removed}) ကြောင်း ရှင်းထုတ်ပြီးပါပြီ!")
    return cleaned

def enrich_zh_segments_with_gpu_director(
    zh_segments: list[dict],
    vocals_path: Optional[Path],
    v_cache: Path,
    work_dir: Path,
    hw: HardwareProfile,
    gpu_info: Optional[dict],
    video_path: Optional[Path] = None,
) -> list[dict]:
    """
    HYBRID PRE-TRANSLATION STEP:
    - If MiniCPM Direct Omni ASR already ran, speakers + monologues + purity metadata are ALREADY locked -> skip 2nd pass!
    - Otherwise run MiniCPM-o 4.5 / Pyannote Community-1 to lock speakers, monologues, text corrections & ref purity.
    """
    if zh_segments and all(bool(s.get("ai_cast_locked")) for s in zh_segments):
        print(
            "  -> [Hybrid Director] MiniCPM Direct Omni ASR already locked speakers & purity -> skipping 2nd GPU pass!"
        )
        return zh_segments

    if (
        cfg.DIARIZER_ENGINE not in ("minicpm", "pyannote", "campplus")
        or gpu_info is None
        or vocals_path is None
        or cfg.SKIP_VOCAL_REMOVE
    ):
        return zh_segments

    cache_file = v_cache / f"ai_director_{cfg.DIARIZER_ENGINE}_pre_cache.json"
    analysis: Optional[dict] = None

    if cache_file.exists() and cache_file.stat().st_size > 20:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached.get("lines"), list) and len(cached["lines"]) == len(zh_segments):
                analysis = cached
                print(
                    f"  [Cache] Reusing Pre-Translation AI Director ({analysis.get('method')})!"
                )
        except Exception:
            analysis = None

    if analysis is None:
        print(
            f"  -> [Hybrid Director] 3060 GPU ({cfg.DIARIZER_ENGINE.upper()}) ဖြင့် ဘာသာမပြန်ခင် "
            f"ဇာတ်ကောင်၊ စိတ်ထဲကတွေးတာနဲ့ တရုတ်စာ စစ်ဆေးနေပါသည်..."
        )
        seg_payload = [
            {
                "start_sec": float(s["start_sec"]),
                "end_sec": float(s["end_sec"]),
                "text": str(s.get("text", "")),
            }
            for s in zh_segments
        ]
        analysis = request_local_ai_voice_analysis_raw(
            cfg.GPU_SERVER_URL, vocals_path, seg_payload, work_dir, hw, video_path=video_path
        )
        if analysis and analysis.get("status") == "ok":
            cache_file.write_text(
                json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"  -> [Hybrid Director OK] method={analysis.get('method')} | speakers={analysis.get('num_speakers')}"
            )

    if not analysis or not isinstance(analysis.get("lines"), list):
        return zh_segments

    actual_method = str(analysis.get("method", ""))
    used_minicpm = "minicpm" in actual_method.lower()

    vocals_mono: Optional[np.ndarray] = None
    vocals_sr = 16000
    if not used_minicpm and vocals_path.exists():
        try:
            v_aud, vocals_sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            vocals_mono = np.mean(v_aud, axis=1)
        except Exception:
            vocals_mono = None

    corrected_cnt = 0
    mono_cnt = 0
    bgm_dropped_cnt = 0
    enriched: list[dict] = []

    line_by_idx = {int(item.get("index", -1)): item for item in analysis["lines"]}

    for idx, orig_seg in enumerate(zh_segments):
        seg = dict(orig_seg)
        item = line_by_idx.get(idx)
        if not item:
            enriched.append(seg)
            continue

        if bool(item.get("is_bgm_singing", False)):
            bgm_dropped_cnt += 1
            continue

        g = str(item.get("gender", "female")).lower()
        sl = int(item.get("speaker_slot", 1))
        vs = str(item.get("voice_size", "normal")).lower()
        spk_lbl = str(item.get("speaker_label", "")).strip().upper()
        if not spk_lbl:
            spk_lbl = f"{'M' if g == 'male' else 'F'}{sl}"

        seg["gender"] = g if g in ("male", "female") else "female"
        seg["speaker_slot"] = max(1, min(5, sl))
        seg["voice_size"] = vs if vs in ("deep", "normal", "high") else "normal"
        seg["speaker_label"] = spk_lbl
        seg["emotion"] = str(item.get("emotion", "NEUTRAL")).upper()
        seg["is_inner_monologue"] = bool(item.get("is_inner_monologue", False))
        seg["ai_cast_locked"] = True
        seg["used_minicpm"] = used_minicpm

        # Propagate single-speaker Voice-Ref Purity metadata
        seg["has_overlap"] = bool(item.get("has_overlap", False))
        seg["clean_ref_start"] = item.get("clean_ref_start")
        seg["clean_ref_end"] = item.get("clean_ref_end")
        seg["ref_purity_score"] = float(item.get("ref_purity_score", 0.0) or 0.0)
        seg["ref_gender_mismatch"] = bool(item.get("ref_gender_mismatch", False))
        seg["snr_db"] = float(item.get("snr_db", 0.0) or 0.0)
        seg["line_f0_hz"] = item.get("line_f0_hz")

        if seg["is_inner_monologue"]:
            mono_cnt += 1

        if used_minicpm:
            seg["f0_gender_confident"] = True
        else:
            line_f0 = item.get("line_f0_hz")
            if line_f0 is None and vocals_mono is not None:
                est_f0, vr = estimate_segment_f0_hz(
                    vocals_mono, vocals_sr, float(seg["start_sec"]), float(seg["end_sec"])
                )
                line_f0 = est_f0 if vr >= 0.35 else None
            seg["f0_gender_confident"] = (
                (g == "male" and line_f0 is not None and float(line_f0) <= 142.0)
                or (g == "female" and line_f0 is not None and float(line_f0) >= 198.0)
            )

        corr_zh = str(item.get("corrected_text", "")).strip()
        orig_zh = str(seg.get("text", "")).strip()
        if corr_zh and corr_zh != orig_zh:
            seg["asr_raw_text"] = orig_zh
            seg["text"] = corr_zh
            corrected_cnt += 1

        enriched.append(seg)

    for new_i, seg in enumerate(enriched, start=1):
        seg["index"] = new_i

    if corrected_cnt or mono_cnt or bgm_dropped_cnt:
        print(
            f"  -> [Hybrid Reasoning Summary] တရုတ်စာပြင်ပြီး: {corrected_cnt} ကြောင်း | "
            f"စိတ်ထဲကတွေးတာ: {mono_cnt} ကြောင်း | သီချင်းစာသားဖယ်ရှား: {bgm_dropped_cnt} ကြောင်း"
        )
    return enriched

def apply_local_ai_casting_and_acting(
    lines: list[DialogueLine],
    vocals_path: Optional[Path],
    v_cache: Path,
    work_dir: Path,
    hw: HardwareProfile,
    gpu_info: Optional[dict],
    video_path: Optional[Path] = None,
) -> None:
    if lines and all(line.ai_cast_locked for line in lines):
        print(f"  -> [AI Director] Pre-translation casting already locked -> skipping duplicate pass!")
        return

    use_local_casting = cfg.DIARIZER_ENGINE in ("minicpm", "pyannote", "campplus")
    if (
        not (use_local_casting or cfg.ENABLE_EMOTION_ACTING)
        or gpu_info is None
        or vocals_path is None
        or cfg.SKIP_VOCAL_REMOVE
    ):
        return

    cache_file = v_cache / f"ai_director_{cfg.DIARIZER_ENGINE}_cache.json"
    analysis: Optional[dict] = None

    if cache_file.exists() and cache_file.stat().st_size > 20:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached.get("lines"), list) and len(cached["lines"]) == len(lines):
                analysis = cached
                print(f"  [Cache] Reusing AI Director ({analysis.get('method')})!")
        except Exception:
            analysis = None

    if analysis is None:
        print(
            f"  -> 3060 GPU ({cfg.DIARIZER_ENGINE.upper()}) ဖြင့် ဇာတ်ကောင်လူခွဲခြင်းနှင့် ခံစားချက်ဖမ်းနေပါသည်..."
        )
        seg_payload = [
            {
                "start_sec": float(l.start_sec),
                "end_sec": float(l.end_sec),
                "text": str(l.chinese_text or ""),
            }
            for l in lines
        ]
        analysis = request_local_ai_voice_analysis_raw(
            cfg.GPU_SERVER_URL, vocals_path, seg_payload, work_dir, hw, video_path=video_path
        )
        if analysis and analysis.get("status") == "ok":
            cache_file.write_text(
                json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"  -> [AI Director OK] method={analysis.get('method')} | speakers={analysis.get('num_speakers')}"
            )

    if not analysis or not isinstance(analysis.get("lines"), list):
        return

    used_minicpm = "minicpm" in str(analysis.get("method", "")).lower()
    vocals_mono: Optional[np.ndarray] = None
    vocals_sr: int = 16000
    if not used_minicpm and vocals_path.exists():
        try:
            v_aud, vocals_sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            vocals_mono = np.mean(v_aud, axis=1)
        except Exception:
            vocals_mono = None

    line_f0_cache: dict[int, tuple[Optional[float], float]] = {}
    if vocals_mono is not None:
        for item in analysis["lines"]:
            idx = int(item.get("index", -1))
            if 0 <= idx < len(lines):
                l_obj = lines[idx]
                line_f0_cache[idx] = estimate_segment_f0_hz(
                    vocals_mono, vocals_sr, l_obj.start_sec, l_obj.end_sec
                )

    emo_summary: dict[str, int] = {}
    kept_gemini_gender_cnt = 0
    f0_verified_override_cnt = 0

    for item in analysis["lines"]:
        idx = int(item.get("index", -1))
        if not (0 <= idx < len(lines)):
            continue
        line = lines[idx]

        # Attach purity metadata for clean voice-ref extraction
        line.has_overlap = bool(item.get("has_overlap", False))
        if item.get("clean_ref_start") is not None:
            line.clean_ref_start = float(item["clean_ref_start"])
        if item.get("clean_ref_end") is not None:
            line.clean_ref_end = float(item["clean_ref_end"])
        line.ref_purity_score = float(item.get("ref_purity_score", 0.0) or 0.0)
        line.ref_gender_mismatch = bool(item.get("ref_gender_mismatch", False))
        line.snr_db = float(item.get("snr_db", 0.0) or 0.0)
        if item.get("line_f0_hz") is not None:
            line.line_f0_hz = float(item["line_f0_hz"])

        if use_local_casting:
            g = item.get("gender")
            vs = item.get("voice_size")
            sl = item.get("speaker_slot")

            if item.get("is_inner_monologue"):
                line.is_inner_monologue = True

            if g in ("male", "female"):
                if used_minicpm or cfg.LOCAL_DIARIZER_OVERRIDE_GENDER:
                    line.gender = g
                elif g != line.gender:
                    f0_srv = item.get("line_f0_hz")
                    f0_loc, vr = line_f0_cache.get(idx, (None, 0.0))
                    f0 = f0_srv if f0_srv is not None else (f0_loc if vr >= 0.35 else None)
                    strong_male = f0 is not None and float(f0) <= 142.0
                    strong_female = f0 is not None and float(f0) >= 198.0
                    if (g == "male" and strong_male) or (g == "female" and strong_female):
                        line.gender = g
                        f0_verified_override_cnt += 1
                    else:
                        kept_gemini_gender_cnt += 1

            if vs in ("deep", "normal", "high"):
                line.voice_size = vs
            if isinstance(sl, int) and 1 <= sl <= 5:
                line.speaker_slot = sl

        if cfg.ENABLE_EMOTION_ACTING:
            emo = str(item.get("emotion", "NEUTRAL")).upper()
            emo_summary[emo] = emo_summary.get(emo, 0) + 1
            if not line.emotion_tag.strip() and emo != "NEUTRAL":
                line.emotion_tag = emo.lower()

    if kept_gemini_gender_cnt or f0_verified_override_cnt:
        print(
            f"  -> [Gender Guard] Kept Gemini context gender on {kept_gemini_gender_cnt} uncertain lines | "
            f"F0-verified overrides: {f0_verified_override_cnt}"
        )

    if emo_summary:
        summary_str = ", ".join(f"{k}:{v}" for k, v in sorted(emo_summary.items()))
        print(f"  -> [AI Emotion Summary] {summary_str}")
