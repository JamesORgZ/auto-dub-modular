"""Central paths, default settings, voice maps, and dub_config.json loader."""

import json
from pathlib import Path
from typing import Literal

# ======================== PORTABLE PATHS ========================
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_SHORT_DIR = BASE_DIR / "input_short"
INPUT_LONG_DIR = BASE_DIR / "input_long"
INPUT_DIR = BASE_DIR / "input_videos"          # Legacy folder (auto-routed: >15 min -> Long, <=15 min -> Short)
OUTPUT_DIR = BASE_DIR / "output"
CACHE_DIR = BASE_DIR / "cache"
VOICE_REFS_DIR = BASE_DIR / "voice_refs"
USER_DATA_DIR = BASE_DIR / "playwright_gemini_profile"
CONFIG_JSON_PATH = BASE_DIR / "dub_config.json"
BLUR_PRESETS_PATH = BASE_DIR / "blur_presets.json"

# ======================== DEFAULT SETTINGS (AUTO-OVERRIDDEN BY app.py / dub_config.json) ========================
# ASR_ENGINE:
#   "minicpm"      -> Pyannote VAD + MiniCPM-o 4.5 Direct Omni ASR (အသံ + ဗီဒီယို + စာတန်း + လူခွဲ တစ်ခေါက်တည်း)
#   "paraformer"   -> Alibaba Paraformer-ZH + MiniCPM/Pyannote Director
#   "whisper"      -> Faster-Whisper
#   "gemini_video" -> Gemini Direct Video Upload
ASR_ENGINE: Literal["minicpm", "paraformer", "whisper", "gemini_video"] = "paraformer"
DIARIZER_ENGINE: Literal["minicpm", "pyannote", "campplus", "gemini"] = "pyannote"
HF_TOKEN = ""

WHISPER_LANGUAGE = "zh"
WHISPER_BEAM_SIZE = 5
GEMINI_TRANSLATE_CHUNK_SIZE = 55

# Gemini Timing-Fit & Auto-Shorten
ENABLE_GEMINI_TIMING_FIT = True
AUTO_SHORTEN_LONG_LINES_WITH_GEMINI = True
BURMESE_CHARS_PER_SEC_BUDGET = 13.5

# Same-Speaker Incomplete-Clause Merge (prevents choppy line-by-line SVO->SOV translations)
MERGE_SAME_SPEAKER_CLAUSES = True
SAME_SPEAKER_MERGE_MAX_GAP_SEC = 0.55
SAME_SPEAKER_MERGE_MAX_DUR_SEC = 5.40
SAME_SPEAKER_MERGE_MAX_ZH_CHARS = 32
CROSS_LINE_CONT_MAX_GAP_SEC = 1.15

# VoxCPM2 GPU Server Settings
MAIN_DUB_ENGINE: Literal["voxcpm", "edge"] = "voxcpm"
USE_GPU_SERVER = True
GPU_SERVER_URL = "http://127.0.0.1:8000"

VOXCPM_CFG_VALUE = 1.65
VOXCPM_STEPS = 15
VOXCPM_BASE_SPEED = 1.12

# Voice Locking & Pure Single-Speaker Ref Extraction
USE_VOICE_REFS_FOR_VOXCPM = True
AUTO_EXTRACT_DRAMA_VOICE_REFS = True          # True = အခြားအသံလုံးဝမပါတဲ့ Pure Single-Speaker Ref ကိုသာ စစ်ယူသုံးမည် (မသန့်ရင် voice_refs/ ကို Fallback ယူမည်)
AUTO_REF_MIN_SEC = 2.2
AUTO_REF_MAX_SEC = 6.5
AUTO_REF_MIN_PURITY_SCORE = 0.50              # Purity score >= 0.50 & zero overlap ဖြစ်မှသာ Clone Ref အဖြစ် ယူမည်
AUTO_REF_NEIGHBOR_GUARD_SEC = 0.28            # တခြားဇာတ်ကောင်အသံနဲ့ အနည်းဆုံး 0.28s ကင်းဝေးရမည်
AUTO_REF_MIN_SNR_DB = 10.0                    # BGM/Noise မကျန်တဲ့ အသံကြည်လင်မှုအနိမ့်ဆုံး (dB)

ENABLE_EMOTION_ACTING = True
ENABLE_VOXCPM_EMOTION_HINT = False            # False = Burmese LoRA Hallucination/အသံပျက် မဖြစ်စေရန် ပိတ်ထားမည်

# Quality & Accuracy Guards
TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS = True
FILTER_GHOST_NOISE_SEGMENTS = True            # True = ခြေသံ/တံခါးသံကို "嗯/啊" လို့ မှားဖမ်းမိတဲ့ အမှိုက်လိုင်းများ ဖျက်ထုတ်မည်
LOCAL_DIARIZER_OVERRIDE_GENDER = False
DEDUPLICATE_ADJACENT_LINES = True
ENABLE_VOXCPM_HALLUCINATION_GUARD = True
MAX_SUBTITLE_TAIL_HOLD_SEC = 0.65

# Subtitle & Gemini Web Options
EXPORT_NEON_HIGH_ASS = True
NEON_GLOW_COLOR = "&H00FFE600"
SUBTITLE_FONT_SIZE_PORTRAIT = 88               # Portrait (1080x1920) မြန်မာစာလုံးအရွယ်အစား
SUBTITLE_FONT_SIZE_LANDSCAPE = 76              # Landscape (1920x1080) မြန်မာစာလုံးအရွယ်အစား
SUBTITLE_NEON_BLUR = 5                         # စာလုံး Neon Glow Blur အား (3~8; 5 = စာလုံးပြတ်သားပြီး အလင်းဖြာ)
SUBTITLE_MARGIN_V_OFFSET = 0                   # မြန်မာစာတန်း အပေါ်/အောက် ချိန်ညှိရန် px (+ = အပေါ်တက်, - = အောက်ဆင်း)
SUBTITLE_HIGH_MARGIN_V = 360
SUBTITLE_LANDSCAPE_MARGIN_V = 95

# Long-Video Auto-Split (Equal chunks, strictly <= 15 minutes each)
LONG_CHUNK_MAX_SEC = 900.0                     # 15 minutes max per chunk (ညီတူညီမျှ ခွဲပေးမည်)

# Final MP4 Rendering (HEVC 1080p 60fps + Upscale + Hardsub Burn-in)
RENDER_FINAL_MP4 = True
BURN_SUBTITLES_INTO_MP4 = True                 # True = _neon_high.ass စာတန်းကို MP4 ပေါ် တစ်ခါတည်း ကပ်ထုတ်မည်
ENABLE_VIDEO_UPSCALE = True                    # True = 1080p Lanczos Upscale + Detail Enhance (Unsharp + Light Denoise)
FINAL_VIDEO_SHORT_SIDE = 1080                  # Portrait -> 1080x1920 | Landscape -> 1920x1080
FINAL_VIDEO_FPS = 30                           # 30 fps output (China AI Short Drama အတွက် အကြည်ဆုံး+အမြန်ဆုံး)
FINAL_HEVC_CQ = 26                             # Quality မြင့်ပြီး File size သေးစေရန် (NVENC CQ 26 / x265 CRF 25)
FINAL_HEVC_PRESET = "p4"                       # NVENC Preset (p4 = RTX 3050/3060 အမြန်ဆုံး+Qualityကောင်း, p6 = အနှေးဆုံးHQ)
FINAL_USE_CUDA_HWACCEL = True                  # True = GPU NVDEC ဖြင့် Decode မြန်အောင်လုပ်မည် (မရရင် Auto Fallback)
FINAL_DUB_VOLUME = 0.95                        # မြန်မာ Dub အသံအတိုးအကျယ်
FINAL_BG_VOLUME = 1.25                         # BGM နောက်ခံအသံအတိုးအကျယ် (ပိုကြားရအောင် တင်ထားသည်)

# Chinese Hardsub Blur (ဗီဒီယိုပေါ်က မူရင်းတရုတ်စာတန်းကို ဝါးဖျောက်ပြီး မြန်မာစာတန်း အပေါ်ကပ်ရန်)
# Mode: "auto" (အလိုအလျောက်ရှာဝါး) | "manual" (blur_tuner.py / config Box သုံး) | "off" (မဝါးပါ)
CHINESE_SUB_BLUR_MODE: Literal["auto", "manual", "off"] = "auto"
# Style: "frosted" (အနားသပ်ချော Blur + မှန်နက်ရိပ် — အလှဆုံး) | "feathered" (အနားသပ်ချော Blur သီးသန့်) | "box" (ရိုးရိုး BoxBlur) | "delogo" (ဘေးအရောင်ဆွဲဖျောက်)
CHINESE_SUB_BLUR_STYLE: Literal["frosted", "feathered", "box", "delogo"] = "frosted"
CHINESE_SUB_BLUR_STRENGTH = 14                 # Blur အား (8 ~ 24; 14 = ကျစ်ကျစ်လျစ်လျစ်နဲ့ တရုတ်စာဖျောက်ပေးမည်)
CHINESE_SUB_BLUR_TINT = 0.25                   # Frosted style အနက်ရိပ်အား (0.0 ~ 0.60; 0.25 = မြန်မာစာပိုထင်ရှား)
CHINESE_SUB_BLUR_DYNAMIC = True                # True = စကားပြောချိန်မှာပဲ Blur ပေါ်ပြီး စကားမပြောချိန် ဗီဒီယိုအကြည်တိုင်းထားမည်
CHINESE_SUB_BLUR_FALLBACK_BOX = True           # Auto-detect မတွေ့ရင် ပုံမှန်အောက်ခြေတရုတ်စာတန်းနေရာကို Fallback ဝါးမည်
CHINESE_SUB_BLUR_ALIGN_MY_SUB = True           # True = မြန်မာစာတန်းကို ဝါးထားတဲ့ တရုတ်စာတန်းနေရာပေါ် တည့်တည့်ချကပ်မည်
# Manual normalized box [x_ratio, y_ratio, w_ratio, h_ratio] (blur_tuner.py မှ တိုက်ရိုက်ချိန် Save နိုင်သည်)
CHINESE_SUB_BLUR_MANUAL_BOX: list[float] = [0.15, 0.835, 0.70, 0.072]

GEMINI_URL = "https://gemini.google.com/app"
GEMINI_WEB_PROMPT = (
    "Generate the Burmese dubbing SRT for this video strictly following your instructions."
)
MAX_WAIT_SECONDS = 300
AUTO_SELECT_PRO = False
GEMINI_FRESH_GUEST_SESSION = True              # True = ဗီဒီယိုတစ်ပုဒ်စီတိုင်း Fresh Guest အသစ်နဲ့ပဲ ဝင်မည် (Cookie/History မသိမ်းပါ)
GEMINI_FRESH_GUEST_PER_CHUNK = False           # False = တစ်ပုဒ်တည်းရဲ့ Chunk တွေအားလုံးကို Guest Chat တစ်ခုတည်းမှာ ဆက်တိုက်ပြန်မည် (ဇာတ်လမ်းအချိတ်အဆက်မိစေရန်)

SKIP_IF_ALL_OUTPUT_EXISTS = True
SKIP_VOCAL_REMOVE = False
MATCH_ORIGINAL_EXPRESSION = True
DEFAULT_MANUAL_GENDER: Literal["male", "female"] = "female"

# Timing & Anti-Cutoff Settings
DEFAULT_RATE_PCT = 14
MIN_RATE_PCT = -2
MAX_RATE_PCT = 34
AUTO_FIT_TTS_DURATION = True

MAX_TTS_SPEED = 1.85
HARD_FIT_MAX_SPEED = 2.08
NO_MID_SENTENCE_CUT = True
ENFORCE_GLOBAL_NON_OVERLAP = True
GAP_GUARD_SEC = 0.04
MAX_SPILLOVER_SEC = 0.35
TRIM_CLIP_EDGE_SILENCE = True

NORMALIZE_CLIP_LOUDNESS = True
TARGET_SPEECH_DBFS = -14.5
MAX_SPEECH_GAIN_BOOST = 14.0


def load_runtime_config() -> None:
    """app.py မှ သိမ်းထားသော dub_config.json Setting များကို အလိုအလျောက် ဖတ်ယူခြင်း"""
    global ASR_ENGINE, DIARIZER_ENGINE, HF_TOKEN, MAIN_DUB_ENGINE, USE_GPU_SERVER
    global GPU_SERVER_URL, VOXCPM_CFG_VALUE, VOXCPM_STEPS, VOXCPM_BASE_SPEED
    global USE_VOICE_REFS_FOR_VOXCPM, AUTO_EXTRACT_DRAMA_VOICE_REFS, ENABLE_EMOTION_ACTING, ENABLE_VOXCPM_EMOTION_HINT
    global ENABLE_GEMINI_TIMING_FIT, AUTO_SHORTEN_LONG_LINES_WITH_GEMINI
    global EXPORT_NEON_HIGH_ASS, AUTO_SELECT_PRO, SKIP_IF_ALL_OUTPUT_EXISTS
    global GEMINI_FRESH_GUEST_SESSION, GEMINI_FRESH_GUEST_PER_CHUNK
    global SKIP_VOCAL_REMOVE, NO_MID_SENTENCE_CUT, ENFORCE_GLOBAL_NON_OVERLAP
    global MAX_TTS_SPEED, MATCH_ORIGINAL_EXPRESSION
    global TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS, LOCAL_DIARIZER_OVERRIDE_GENDER
    global DEDUPLICATE_ADJACENT_LINES, ENABLE_VOXCPM_HALLUCINATION_GUARD
    global MERGE_SAME_SPEAKER_CLAUSES
    global LONG_CHUNK_MAX_SEC, RENDER_FINAL_MP4, BURN_SUBTITLES_INTO_MP4
    global ENABLE_VIDEO_UPSCALE, FINAL_VIDEO_SHORT_SIDE, FINAL_VIDEO_FPS
    global FINAL_HEVC_CQ, FINAL_HEVC_PRESET, FINAL_USE_CUDA_HWACCEL, FINAL_DUB_VOLUME, FINAL_BG_VOLUME
    global CHINESE_SUB_BLUR_MODE, CHINESE_SUB_BLUR_STRENGTH
    global CHINESE_SUB_BLUR_FALLBACK_BOX, CHINESE_SUB_BLUR_ALIGN_MY_SUB
    global CHINESE_SUB_BLUR_MANUAL_BOX, CHINESE_SUB_BLUR_STYLE, CHINESE_SUB_BLUR_TINT, CHINESE_SUB_BLUR_DYNAMIC
    global SUBTITLE_FONT_SIZE_PORTRAIT, SUBTITLE_FONT_SIZE_LANDSCAPE, SUBTITLE_NEON_BLUR, SUBTITLE_MARGIN_V_OFFSET

    if not CONFIG_JSON_PATH.exists():
        return
    try:
        cfg = json.loads(CONFIG_JSON_PATH.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            return
        ASR_ENGINE = cfg.get("asr_engine", ASR_ENGINE)
        DIARIZER_ENGINE = cfg.get("diarizer_engine", DIARIZER_ENGINE)
        HF_TOKEN = str(cfg.get("hf_token", HF_TOKEN)).strip()
        MAIN_DUB_ENGINE = cfg.get("main_dub_engine", MAIN_DUB_ENGINE)
        USE_GPU_SERVER = bool(cfg.get("use_gpu_server", USE_GPU_SERVER))
        GPU_SERVER_URL = str(cfg.get("gpu_server_url", GPU_SERVER_URL)).strip()
        VOXCPM_CFG_VALUE = float(cfg.get("voxcpm_cfg_value", VOXCPM_CFG_VALUE))
        VOXCPM_STEPS = int(cfg.get("voxcpm_steps", VOXCPM_STEPS))
        VOXCPM_BASE_SPEED = float(cfg.get("voxcpm_base_speed", VOXCPM_BASE_SPEED))
        MAX_TTS_SPEED = float(cfg.get("max_tts_speed", MAX_TTS_SPEED))
        USE_VOICE_REFS_FOR_VOXCPM = bool(cfg.get("use_voice_refs", USE_VOICE_REFS_FOR_VOXCPM))
        AUTO_EXTRACT_DRAMA_VOICE_REFS = bool(
            cfg.get("auto_extract_drama_voice_refs", AUTO_EXTRACT_DRAMA_VOICE_REFS)
        )
        ENABLE_EMOTION_ACTING = bool(cfg.get("enable_emotion_acting", ENABLE_EMOTION_ACTING))
        ENABLE_VOXCPM_EMOTION_HINT = bool(cfg.get("enable_voxcpm_emotion_hint", ENABLE_VOXCPM_EMOTION_HINT))
        ENABLE_GEMINI_TIMING_FIT = bool(cfg.get("enable_gemini_timing_fit", ENABLE_GEMINI_TIMING_FIT))
        AUTO_SHORTEN_LONG_LINES_WITH_GEMINI = bool(
            cfg.get("auto_shorten_long_lines", AUTO_SHORTEN_LONG_LINES_WITH_GEMINI)
        )
        EXPORT_NEON_HIGH_ASS = bool(cfg.get("export_neon_high_ass", EXPORT_NEON_HIGH_ASS))
        AUTO_SELECT_PRO = bool(cfg.get("auto_select_pro", AUTO_SELECT_PRO))
        GEMINI_FRESH_GUEST_SESSION = bool(
            cfg.get("gemini_fresh_guest_session", GEMINI_FRESH_GUEST_SESSION)
        )
        GEMINI_FRESH_GUEST_PER_CHUNK = bool(
            cfg.get("gemini_fresh_guest_per_chunk", GEMINI_FRESH_GUEST_PER_CHUNK)
        )
        SKIP_IF_ALL_OUTPUT_EXISTS = bool(cfg.get("skip_if_exists", SKIP_IF_ALL_OUTPUT_EXISTS))
        SKIP_VOCAL_REMOVE = bool(cfg.get("skip_vocal_remove", SKIP_VOCAL_REMOVE))
        NO_MID_SENTENCE_CUT = bool(cfg.get("no_mid_sentence_cut", NO_MID_SENTENCE_CUT))
        ENFORCE_GLOBAL_NON_OVERLAP = bool(cfg.get("enforce_non_overlap", ENFORCE_GLOBAL_NON_OVERLAP))
        MATCH_ORIGINAL_EXPRESSION = ENABLE_EMOTION_ACTING
        TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS = bool(cfg.get("tighten_asr_timestamps", TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS))
        LOCAL_DIARIZER_OVERRIDE_GENDER = bool(cfg.get("local_diarizer_override_gender", LOCAL_DIARIZER_OVERRIDE_GENDER))
        DEDUPLICATE_ADJACENT_LINES = bool(cfg.get("deduplicate_adjacent_lines", DEDUPLICATE_ADJACENT_LINES))
        ENABLE_VOXCPM_HALLUCINATION_GUARD = bool(cfg.get("enable_voxcpm_hallucination_guard", ENABLE_VOXCPM_HALLUCINATION_GUARD))
        MERGE_SAME_SPEAKER_CLAUSES = bool(cfg.get("merge_same_speaker_clauses", MERGE_SAME_SPEAKER_CLAUSES))
        LONG_CHUNK_MAX_SEC = min(900.0, max(120.0, float(cfg.get("long_chunk_max_sec", LONG_CHUNK_MAX_SEC))))
        RENDER_FINAL_MP4 = bool(cfg.get("render_final_mp4", RENDER_FINAL_MP4))
        BURN_SUBTITLES_INTO_MP4 = bool(cfg.get("burn_subtitles_into_mp4", BURN_SUBTITLES_INTO_MP4))
        ENABLE_VIDEO_UPSCALE = bool(cfg.get("enable_video_upscale", ENABLE_VIDEO_UPSCALE))
        FINAL_VIDEO_SHORT_SIDE = int(cfg.get("final_video_short_side", FINAL_VIDEO_SHORT_SIDE))
        FINAL_VIDEO_FPS = int(cfg.get("final_video_fps", FINAL_VIDEO_FPS))
        FINAL_HEVC_CQ = int(cfg.get("final_hevc_cq", FINAL_HEVC_CQ))
        hevc_p = str(cfg.get("final_hevc_preset", FINAL_HEVC_PRESET)).strip().lower()
        if hevc_p in ("p1", "p2", "p3", "p4", "p5", "p6", "p7"):
            FINAL_HEVC_PRESET = hevc_p
        FINAL_USE_CUDA_HWACCEL = bool(cfg.get("final_use_cuda_hwaccel", FINAL_USE_CUDA_HWACCEL))
        FINAL_DUB_VOLUME = float(cfg.get("final_dub_volume", FINAL_DUB_VOLUME))
        FINAL_BG_VOLUME = float(cfg.get("final_bg_volume", FINAL_BG_VOLUME))
        blur_mode = str(cfg.get("chinese_sub_blur_mode", CHINESE_SUB_BLUR_MODE)).strip().lower()
        if blur_mode in ("auto", "manual", "off"):
            CHINESE_SUB_BLUR_MODE = blur_mode  # type: ignore[assignment]
        CHINESE_SUB_BLUR_STRENGTH = max(4, min(32, int(cfg.get("chinese_sub_blur_strength", CHINESE_SUB_BLUR_STRENGTH))))
        CHINESE_SUB_BLUR_FALLBACK_BOX = bool(
            cfg.get("chinese_sub_blur_fallback_box", CHINESE_SUB_BLUR_FALLBACK_BOX)
        )
        CHINESE_SUB_BLUR_ALIGN_MY_SUB = bool(
            cfg.get("chinese_sub_blur_align_my_sub", CHINESE_SUB_BLUR_ALIGN_MY_SUB)
        )
        manual_box = cfg.get("chinese_sub_blur_manual_box")
        if isinstance(manual_box, list) and len(manual_box) == 4:
            CHINESE_SUB_BLUR_MANUAL_BOX = [float(v) for v in manual_box]
        blur_style = str(cfg.get("chinese_sub_blur_style", CHINESE_SUB_BLUR_STYLE)).strip().lower()
        if blur_style in ("frosted", "feathered", "box", "delogo"):
            CHINESE_SUB_BLUR_STYLE = blur_style  # type: ignore[assignment]
        CHINESE_SUB_BLUR_TINT = max(0.0, min(0.65, float(cfg.get("chinese_sub_blur_tint", CHINESE_SUB_BLUR_TINT))))
        CHINESE_SUB_BLUR_DYNAMIC = bool(cfg.get("chinese_sub_blur_dynamic", CHINESE_SUB_BLUR_DYNAMIC))
        SUBTITLE_FONT_SIZE_PORTRAIT = max(36, min(140, int(cfg.get("subtitle_font_size_portrait", SUBTITLE_FONT_SIZE_PORTRAIT))))
        SUBTITLE_FONT_SIZE_LANDSCAPE = max(32, min(130, int(cfg.get("subtitle_font_size_landscape", SUBTITLE_FONT_SIZE_LANDSCAPE))))
        SUBTITLE_NEON_BLUR = max(0, min(12, int(cfg.get("subtitle_neon_blur", SUBTITLE_NEON_BLUR))))
        SUBTITLE_MARGIN_V_OFFSET = max(-250, min(250, int(cfg.get("subtitle_margin_v_offset", SUBTITLE_MARGIN_V_OFFSET))))
        print(
            f"[Config Loaded] ASR={ASR_ENGINE} | Diarizer={DIARIZER_ENGINE} | "
            f"TimingFit={ENABLE_GEMINI_TIMING_FIT} | AutoShorten={AUTO_SHORTEN_LONG_LINES_WITH_GEMINI} | "
            f"Emotion={ENABLE_EMOTION_ACTING} (Hint={ENABLE_VOXCPM_EMOTION_HINT}) | "
            f"PureAutoRef={AUTO_EXTRACT_DRAMA_VOICE_REFS} | NoCut={NO_MID_SENTENCE_CUT}"
        )
    except Exception as e:
        print(f"[Config Warn] Could not load dub_config.json: {e}")


VOICE_STYLE_MAP = {
    ("male", "deep"): ("my-MM-ThihaNeural", -2, "volume=-2dB,highpass=f=85"),
    ("male", "normal"): ("my-MM-ThihaNeural", 0, "volume=-2dB,highpass=f=85"),
    ("male", "high"): ("my-MM-ThihaNeural", 2, "volume=-2dB,highpass=f=95"),
    ("female", "deep"): ("my-MM-NilarNeural", -2, "volume=-2dB,highpass=f=90"),
    ("female", "normal"): ("my-MM-NilarNeural", 0, "volume=-2dB,highpass=f=90"),
    ("female", "high"): ("my-MM-NilarNeural", 2, "volume=-2dB,highpass=f=105"),
}

SLOT_PITCH_OFFSET = {1: 0, 2: -2, 3: 2, 4: -1, 5: 1}

SHORT_EMOTION_CUES: dict[str, str] = {
    "angry": "firm, sharp angry tone",
    "furious": "strong, intense angry tone",
    "shout": "loud, urgent emphatic voice",
    "crying": "soft, sad, tearful emotional tone",
    "sad": "sad, gentle sorrowful voice",
    "whisper": "quiet, hushed soft voice",
    "soft": "gentle, soft tender voice",
    "panicked": "urgent, anxious nervous tone",
    "fearful": "nervous, worried gentle voice",
    "surprised": "surprised, expressive tone",
    "mocking": "cold, dry sarcastic tone",
    "cold": "calm, cold stern tone",
    "cute": "sweet, cute, playful coquettish tone",
    "sweet": "warm, sweet, affectionate gentle tone",
    "happy": "warm, bright cheerful voice",
    "excited": "lively, energetic upbeat voice",
    "urgent": "urgent, firm clear voice",
    "normal": "",
}
