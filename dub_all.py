"""
Myanmar AI Auto-Dubbing Pipeline (Modular GPU Server Edition)
-------------------------------------------------------------
Entry point: `python dub_all.py`

Modules live in `dub_modules/`:
  - config.py        : Paths & dub_config.json settings
  - models.py        : DialogueLine, tag/text cleaning, SRT/ASS I/O
  - gpu_client.py    : 3060 GPU Server HTTP client (ASR, Diarizer, VoxCPM2)
  - script_guards.py : Ghost-noise filter, timing tighten, clause merge, GPU director
  - gemini_web.py    : Playwright Gemini Web translation & Guest popup auto-dismiss
  - voice_refs.py    : Voice locking & pure single-speaker ref extraction
  - audio_dub.py     : Demucs, expression acting, VoxCPM2/Edge-TTS, streaming WAV stitch
  - blur_engine.py   : Chinese hardsub auto-detect, blur_presets.json, feathered/dynamic blur
  - video_render.py  : Video probe, <=15min equal split, HEVC NVENC/x265 live-progress render
"""

# 8GB/single-PC patch (Pip): cap CPU thread pools BEFORE numpy/torch
# load. On this PC, uncapped all-core CPU load hard-powered the
# machine off three times (Kernel-Power 41); child processes
# (Demucs) inherit these limits.
import os as _os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "4")

import asyncio
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import soundfile as sf

from auto_hardware import HardwareProfile, detect_hardware_profile
from dub_modules import config as cfg
from dub_modules.audio_dub import (
    build_dub_wav,
    create_full_small_video,
    extract_and_remove_vocals,
    stitch_chunk_wavs_streaming,
)
from dub_modules.blur_engine import (
    compute_ass_margin_v_for_blur_box,
    detect_chinese_subtitle_blur_box,
    load_effective_blur_settings,
)
from dub_modules.gemini_web import (
    GeminiVideoSession,
    fetch_script_via_gemini_web,
    translate_zh_segments_via_gemini_web,
)
from dub_modules.gpu_client import (
    check_gpu_server_alive,
    request_local_asr_transcribe,
)
from dub_modules.models import (
    DialogueLine,
    DubbingScript,
    format_srt_time,
    get_video_cache_dir,
    is_skip_bgm_marker,
    load_lines_from_srt_file,
    run_cmd,
    save_asr_zh_srt,
    save_clean_srt,
    save_neon_high_ass,
    save_script_cache,
    strip_all_tags,
)
from dub_modules.script_guards import (
    apply_vocative_gender_guard,
    deduplicate_dialogue_lines,
    enrich_zh_segments_with_gpu_director,
    filter_ghost_noise_segments,
    merge_same_speaker_incomplete_clauses,
    tighten_asr_segments_on_vocals,
)
from dub_modules.video_render import (
    compute_equal_chunks,
    compute_target_1080p_size,
    probe_video_info,
    render_final_mp4,
)

# Re-export load_runtime_config for backward compatibility (e.g. app.py)
load_runtime_config = cfg.load_runtime_config


async def get_dialogue_lines(
    safe_video: Path,
    vocals_path: Path,
    v_cache: Path,
    work_dir: Path,
    stem: str,
    hw: HardwareProfile,
    gpu_info: Optional[dict],
    gemini_session: Optional[GeminiVideoSession] = None,
    prev_context_lines: Optional[list[DialogueLine]] = None,
) -> list[DialogueLine]:
    script_cache_json = v_cache / f"dialogue_script_{cfg.ASR_ENGINE}_{cfg.DIARIZER_ENGINE}.json"

    if script_cache_json.exists() and script_cache_json.stat().st_size > 0:
        print(f"  [Cache] Reusing cached dialogue script ({cfg.ASR_ENGINE} + {cfg.DIARIZER_ENGINE})!")
        script = DubbingScript.model_validate_json(
            script_cache_json.read_text(encoding="utf-8")
        )
        lines = []
        for line in sorted(script.lines, key=lambda x: x.start_sec):
            clean_txt = strip_all_tags(line.burmese_text)
            if clean_txt and not is_skip_bgm_marker(clean_txt):
                line.burmese_text = clean_txt
                lines.append(line)
        return lines

    if cfg.ASR_ENGINE in ("minicpm", "paraformer", "whisper") and gpu_info is not None:
        asr_cache = v_cache / f"asr_{cfg.ASR_ENGINE}_zh_segments.json"
        zh_segments: Optional[list[dict]] = None

        if asr_cache.exists() and asr_cache.stat().st_size > 20:
            try:
                cached_w = json.loads(asr_cache.read_text(encoding="utf-8"))
                if isinstance(cached_w.get("segments"), list) and cached_w["segments"]:
                    zh_segments = cached_w["segments"]
                    print(
                        f"  [Cache] Reusing {cfg.ASR_ENGINE.upper()} Chinese SRT ({len(zh_segments)} lines)!"
                    )
            except Exception:
                zh_segments = None

        if zh_segments is None:
            if cfg.ASR_ENGINE == "minicpm":
                print(
                    "  -> [MiniCPM Direct Omni ASR] 3060 GPU ဖြင့် ဗီဒီယို+အသံ+စာတန်း ကြည့်ပြီး "
                    "တရုတ်စာတိုက်ရိုက်ဖမ်း + လူခွဲ + စိတ်ထဲကတွေးတာ စစ်နေပါသည်..."
                )
            else:
                print(
                    f"  -> 3060 GPU ({cfg.ASR_ENGINE.upper()}) ဖြင့် တစ်ခွန်းချင်း တရုတ် SRT အတိအကျ ထုတ်နေပါသည်..."
                )
            w_res = await asyncio.to_thread(
                request_local_asr_transcribe,
                cfg.GPU_SERVER_URL,
                vocals_path,
                work_dir,
                hw,
                cfg.ASR_ENGINE,
                cfg.WHISPER_LANGUAGE,
                cfg.WHISPER_BEAM_SIZE,
                safe_video if cfg.ASR_ENGINE == "minicpm" else None,
            )
            if w_res and w_res.get("status") == "ok" and w_res.get("segments"):
                zh_segments = w_res["segments"]
                asr_cache.write_text(
                    json.dumps(w_res, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                save_asr_zh_srt(zh_segments, v_cache / f"asr_{cfg.ASR_ENGINE}_zh.srt")
                print(
                    f"  -> [ASR OK] {len(zh_segments)} clean lines in {w_res.get('elapsed_sec')}s "
                    f"({w_res.get('model')} | {w_res.get('device')})"
                )

        if zh_segments:
            zh_segments = await asyncio.to_thread(
                filter_ghost_noise_segments, zh_segments, vocals_path
            )
            zh_segments = await asyncio.to_thread(
                tighten_asr_segments_on_vocals, zh_segments, vocals_path
            )
            zh_segments = await asyncio.to_thread(
                enrich_zh_segments_with_gpu_director,
                zh_segments,
                vocals_path,
                v_cache,
                work_dir,
                hw,
                gpu_info,
                safe_video,
            )
            zh_segments = await asyncio.to_thread(
                merge_same_speaker_incomplete_clauses,
                zh_segments,
            )
            lines = await translate_zh_segments_via_gemini_web(
                zh_segments, hw, session=gemini_session, initial_context_lines=prev_context_lines
            )
            lines = deduplicate_dialogue_lines(lines)
            apply_vocative_gender_guard(lines)
            if lines:
                save_script_cache(lines, script_cache_json)
                return lines
        else:
            print("  [Fallback] 3060 ASR မရသေး၍ ဗီဒီယိုတင်သည့်နည်း (Gemini Video) သို့ ပြောင်းသုံးပါမည်။")

    full_small_video = create_full_small_video(safe_video, vocals_path, v_cache, stem, hw)
    lines = await fetch_script_via_gemini_web(full_small_video, hw, session=gemini_session)
    apply_vocative_gender_guard(lines)
    save_script_cache(lines, script_cache_json)
    return lines

def _resolve_output_paths(video_path: Path) -> tuple[Path, str, Path, Path, Path, Path, Path]:
    cfg.OUTPUT_DIR.mkdir(exist_ok=True)
    stem = video_path.stem
    safe_folder_name = stem.rstrip(" .") or "video_output"
    file_stem = stem
    if len(str(cfg.OUTPUT_DIR / safe_folder_name / f"{file_stem}_neon_high.ass")) > 215:
        short_hash = hashlib.md5(stem.encode("utf-8")).hexdigest()[:6]
        safe_base = re.sub(r'[\\/:*?"<>|]+', "_", stem).strip(" .")[:42].rstrip(" .")
        safe_folder_name = f"{safe_base}_{short_hash}"
        file_stem = safe_folder_name
        print(
            f"  -> [Path Guard] ဖိုင်နာမည်ရှည်လွန်း၍ Windows Limit မကျော်အောင် '{safe_folder_name}' အဖြစ် အတိုချုံ့သိမ်းပါမည်"
        )
    video_out_dir = cfg.OUTPUT_DIR / safe_folder_name
    video_out_dir.mkdir(parents=True, exist_ok=True)

    out_mp4 = video_out_dir / f"{file_stem}.mp4"
    out_srt = video_out_dir / f"{file_stem}.srt"
    out_ass = video_out_dir / f"{file_stem}_neon_high.ass"
    out_dub_wav = video_out_dir / f"{file_stem}_dub.wav"
    out_bg_wav = video_out_dir / f"{file_stem}_bg.wav"
    return video_out_dir, file_stem, out_mp4, out_srt, out_ass, out_dub_wav, out_bg_wav

def _log_gpu_status(gpu_info: Optional[dict]) -> None:
    if not cfg.USE_GPU_SERVER:
        return
    if gpu_info:
        print(
            f"  [GPU Server ON] Connected to {cfg.GPU_SERVER_URL} "
            f"({gpu_info.get('gpu')} | {gpu_info.get('model')} | LoRA={gpu_info.get('lora_loaded')} | "
            f"Paraformer={gpu_info.get('paraformer_available')} | Pyannote={gpu_info.get('pyannote_installed')} | "
            f"MiniCPM_ASR={gpu_info.get('minicpm_direct_asr', False)})"
        )
    else:
        print(
            f"  [GPU Server OFF/Unreachable] {cfg.GPU_SERVER_URL} မပွင့်သေးလို့ Local Mode သုံးပါမည်။"
        )

def _print_final_outputs(
    stem: str,
    video_out_dir: Path,
    out_mp4: Path,
    out_srt: Path,
    out_ass: Path,
    out_dub_wav: Path,
    out_bg_wav: Path,
) -> None:
    print(f"\nDone [{stem}] -> {video_out_dir} ထဲမှာ ထွက်လာတဲ့ ဖိုင်များ:")
    idx = 1
    if out_mp4.exists():
        mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
        print(f"  {idx}. {out_mp4.name}  (Final HEVC 1080p {cfg.FINAL_VIDEO_FPS or 'src'}fps MP4 + Hardsub | {mb:.1f} MB)")
        idx += 1
    if out_srt.exists():
        print(f"  {idx}. {out_srt.name}  (Burmese SRT)")
        idx += 1
    if out_ass.exists():
        print(f"  {idx}. {out_ass.name}  (Neon High ASS Subtitle)")
        idx += 1
    if out_dub_wav.exists():
        print(f"  {idx}. {out_dub_wav.name}  (Main Dub - VoxCPM2 Burmese LoRA)")
        idx += 1
    if out_bg_wav.exists():
        print(f"  {idx}. {out_bg_wav.name}  (Clean BGM)")

async def process_short_video(
    video_path: Path, hw: HardwareProfile, vinfo: dict
) -> None:
    print("\n==================================================")
    print(
        f"[SHORT VIDEO] {video_path.name} "
        f"({vinfo['duration_sec']/60.0:.1f} min | {vinfo['width']}x{vinfo['height']} @ {vinfo['fps']}fps)"
    )
    print("==================================================")

    video_out_dir, file_stem, out_mp4, out_srt, out_ass, out_dub_wav, out_bg_wav = (
        _resolve_output_paths(video_path)
    )
    target_w, target_h = compute_target_1080p_size(
        vinfo["width"], vinfo["height"], cfg.FINAL_VIDEO_SHORT_SIDE
    )

    blur_settings = load_effective_blur_settings(video_path)
    core_ready = (
        out_srt.exists()
        and out_dub_wav.exists()
        and out_bg_wav.exists()
    )
    if cfg.SKIP_IF_ALL_OUTPUT_EXISTS and core_ready and (not cfg.RENDER_FINAL_MP4 or out_mp4.exists()):
        print(f"  [Skip] Already completed all outputs in: {video_out_dir}")
        return

    if core_ready and cfg.RENDER_FINAL_MP4 and not out_mp4.exists():
        print("  [Resume] SRT + Dub + BG ရှိပြီးသားမို့ Blur/ASS ချိန်ညှိပြီး Final MP4 တစ်ခါတည်း Render လုပ်ပါမည်...")
        resume_lines = await asyncio.to_thread(load_lines_from_srt_file, out_srt)
        blur_box = await asyncio.to_thread(
            detect_chinese_subtitle_blur_box,
            video_path,
            vinfo,
            target_w,
            target_h,
            hw,
            resume_lines or None,
            blur_settings,
        )
        if resume_lines and (cfg.EXPORT_NEON_HIGH_ASS or cfg.BURN_SUBTITLES_INTO_MP4):
            ass_mv = compute_ass_margin_v_for_blur_box(blur_box, target_w, target_h, blur_settings)
            save_neon_high_ass(
                resume_lines,
                out_ass,
                play_res_x=target_w,
                play_res_y=target_h,
                margin_v_override=ass_mv,
                font_size_override=blur_settings.get("font_size_override"),
            )
            print(f"  -> Rebuilt Neon High ASS ({target_w}x{target_h}) to match Blur/Font settings.")
        await asyncio.to_thread(
            render_final_mp4,
            video_path,
            out_dub_wav,
            out_bg_wav,
            out_ass,
            out_mp4,
            vinfo,
            hw,
            blur_box,
            blur_settings,
            resume_lines or None,
        )
        _print_final_outputs(file_stem, video_out_dir, out_mp4, out_srt, out_ass, out_dub_wav, out_bg_wav)
        return

    gpu_info = check_gpu_server_alive(cfg.GPU_SERVER_URL) if cfg.USE_GPU_SERVER else None
    _log_gpu_status(gpu_info)
    v_cache = get_video_cache_dir(video_path)

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        safe_video = work_dir / f"input{video_path.suffix.lower()}"
        shutil.copyfile(video_path, safe_video)

        _, vocals_path = extract_and_remove_vocals(
            safe_video, work_dir, v_cache, out_bg_wav, hw
        )
        lines = await get_dialogue_lines(
            safe_video,
            vocals_path,
            v_cache,
            work_dir,
            file_stem,
            hw,
            gpu_info,
        )
        if not lines:
            print("  [Skip] No dialogue lines available.")
            return

        blur_box = (
            await asyncio.to_thread(
                detect_chinese_subtitle_blur_box,
                video_path,
                vinfo,
                target_w,
                target_h,
                hw,
                lines,
                blur_settings,
            )
            if cfg.RENDER_FINAL_MP4
            else None
        )
        ass_margin_v = compute_ass_margin_v_for_blur_box(blur_box, target_w, target_h, blur_settings)

        save_clean_srt(lines, out_srt)
        print(f"  -> Saved clean SRT: {out_srt}")
        if cfg.EXPORT_NEON_HIGH_ASS or cfg.BURN_SUBTITLES_INTO_MP4:
            save_neon_high_ass(
                lines,
                out_ass,
                play_res_x=target_w,
                play_res_y=target_h,
                margin_v_override=ass_margin_v,
                font_size_override=blur_settings.get("font_size_override"),
            )
            print(f"  -> Saved Neon High ASS ({target_w}x{target_h}): {out_ass}")

        await build_dub_wav(
            lines,
            work_dir,
            v_cache,
            out_dub_wav,
            hw,
            vocals_path=vocals_path,
            gpu_info=gpu_info,
            video_path=safe_video,
            drama_stem=file_stem,
        )

    if cfg.RENDER_FINAL_MP4:
        await asyncio.to_thread(
            render_final_mp4,
            video_path,
            out_dub_wav,
            out_bg_wav,
            out_ass,
            out_mp4,
            vinfo,
            hw,
            blur_box,
            blur_settings,
            lines,
        )

    _print_final_outputs(
        file_stem, video_out_dir, out_mp4, out_srt, out_ass, out_dub_wav, out_bg_wav
    )

async def process_long_video(
    video_path: Path, hw: HardwareProfile, vinfo: dict
) -> None:
    total_dur = float(vinfo["duration_sec"])
    chunks = compute_equal_chunks(total_dur, cfg.LONG_CHUNK_MAX_SEC)
    num_chunks = len(chunks)
    if num_chunks <= 1:
        await process_short_video(video_path, hw, vinfo)
        return

    each_min = (total_dur / float(num_chunks)) / 60.0
    print("\n==================================================")
    print(
        f"[LONG VIDEO] {video_path.name} "
        f"({total_dur/60.0:.1f} min | {vinfo['width']}x{vinfo['height']} @ {vinfo['fps']}fps)"
    )
    print(
        f"  -> Equal Auto-Split: {num_chunks} chunks x {each_min:.2f} min each (strictly <= 15.0 min)"
    )
    print("==================================================")

    video_out_dir, file_stem, out_mp4, out_srt, out_ass, out_dub_wav, out_bg_wav = (
        _resolve_output_paths(video_path)
    )
    target_w, target_h = compute_target_1080p_size(
        vinfo["width"], vinfo["height"], cfg.FINAL_VIDEO_SHORT_SIDE
    )

    blur_settings = load_effective_blur_settings(video_path)
    core_ready = (
        out_srt.exists()
        and out_dub_wav.exists()
        and out_bg_wav.exists()
    )
    if cfg.SKIP_IF_ALL_OUTPUT_EXISTS and core_ready and (not cfg.RENDER_FINAL_MP4 or out_mp4.exists()):
        print(f"  [Skip] Already completed all outputs in: {video_out_dir}")
        return

    if core_ready and cfg.RENDER_FINAL_MP4 and not out_mp4.exists():
        print("  [Resume] Stitched SRT + Dub + BG ရှိပြီးသားမို့ Blur/ASS ချိန်ညှိပြီး Final MP4 တစ်ခါတည်း Render လုပ်ပါမည်...")
        resume_lines = await asyncio.to_thread(load_lines_from_srt_file, out_srt)
        blur_box = await asyncio.to_thread(
            detect_chinese_subtitle_blur_box,
            video_path,
            vinfo,
            target_w,
            target_h,
            hw,
            resume_lines or None,
            blur_settings,
        )
        if resume_lines and (cfg.EXPORT_NEON_HIGH_ASS or cfg.BURN_SUBTITLES_INTO_MP4):
            ass_mv = compute_ass_margin_v_for_blur_box(blur_box, target_w, target_h, blur_settings)
            save_neon_high_ass(
                resume_lines,
                out_ass,
                play_res_x=target_w,
                play_res_y=target_h,
                margin_v_override=ass_mv,
                font_size_override=blur_settings.get("font_size_override"),
            )
            print(f"  -> Rebuilt Stitched Neon High ASS ({target_w}x{target_h}) to match Blur/Font settings.")
        await asyncio.to_thread(
            render_final_mp4,
            video_path,
            out_dub_wav,
            out_bg_wav,
            out_ass,
            out_mp4,
            vinfo,
            hw,
            blur_box,
            blur_settings,
            resume_lines or None,
        )
        _print_final_outputs(file_stem, video_out_dir, out_mp4, out_srt, out_ass, out_dub_wav, out_bg_wav)
        return

    gpu_info = check_gpu_server_alive(cfg.GPU_SERVER_URL) if cfg.USE_GPU_SERVER else None
    _log_gpu_status(gpu_info)
    v_cache = get_video_cache_dir(video_path)

    all_global_lines: list[DialogueLine] = []
    dub_chunk_entries: list[tuple[float, float, Path]] = []
    bg_chunk_entries: list[tuple[float, float, Path]] = []

    need_visual_chunk = (
        cfg.DIARIZER_ENGINE in ("minicpm", "pyannote", "campplus")
        or cfg.ASR_ENGINE in ("minicpm", "gemini_video")
    )

    long_gemini_session = GeminiVideoSession(hw, label=file_stem[:28])
    try:
        for c_idx, (c_start, c_end) in enumerate(chunks, start=1):
            c_dur = max(0.5, c_end - c_start)
            chunk_cache = v_cache / f"long_chunk_{c_idx:03d}_of_{num_chunks:03d}"
            chunk_cache.mkdir(parents=True, exist_ok=True)

            chunk_dub = chunk_cache / "chunk_dub.wav"
            chunk_bg = chunk_cache / "chunk_bg.wav"
            chunk_lines_json = chunk_cache / "chunk_lines.json"

            print(
                f"\n  ---------------- [Chunk {c_idx}/{num_chunks}] "
                f"{format_srt_time(c_start)} --> {format_srt_time(c_end)} ({c_dur/60.0:.2f} min) ----------------"
            )

            chunk_lines: list[DialogueLine] = []
            if (
                chunk_dub.exists()
                and chunk_dub.stat().st_size > 100
                and chunk_bg.exists()
                and chunk_bg.stat().st_size > 100
                and chunk_lines_json.exists()
            ):
                print(f"  [Chunk Cache] Reusing completed Chunk {c_idx}/{num_chunks}!")
                parsed_c = DubbingScript.model_validate_json(
                    chunk_lines_json.read_text(encoding="utf-8")
                )
                chunk_lines = parsed_c.lines
            else:
                with tempfile.TemporaryDirectory() as ctmp:
                    c_work = Path(ctmp)

                    # Extract lightweight visual proxy chunk directly from source (no multi-GB full copy!)
                    chunk_video_proxy: Optional[Path] = None
                    if need_visual_chunk:
                        proxy_p = c_work / "visual_proxy_480p_10fps.mp4"
                        try:
                            run_cmd(
                                [
                                    hw.ffmpeg_bin,
                                    "-y",
                                    "-threads",
                                    str(hw.ffmpeg_threads),
                                    "-ss",
                                    f"{c_start:.3f}",
                                    "-i",
                                    str(video_path),
                                    "-t",
                                    f"{c_dur:.3f}",
                                    "-an",
                                    "-vf",
                                    "scale=w=480:h=854:force_original_aspect_ratio=decrease,"
                                    "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=10",
                                    "-c:v",
                                    "libx264",
                                    "-preset",
                                    "ultrafast",
                                    "-crf",
                                    "28",
                                    "-movflags",
                                    "+faststart",
                                    str(proxy_p),
                                ],
                                f"Preparing visual proxy for Chunk {c_idx}/{num_chunks}",
                            )
                            if proxy_p.exists() and proxy_p.stat().st_size > 1000:
                                chunk_video_proxy = proxy_p
                        except Exception as p_err:
                            print(f"  [Chunk Proxy Warn] {p_err}")

                    _, vocals_path = extract_and_remove_vocals(
                        video_path,
                        c_work,
                        chunk_cache,
                        chunk_bg,
                        hw,
                        clip_start_sec=c_start,
                        clip_dur_sec=c_dur,
                    )

                    chunk_lines = await get_dialogue_lines(
                        chunk_video_proxy if chunk_video_proxy is not None else video_path,
                        vocals_path,
                        chunk_cache,
                        c_work,
                        f"{file_stem}_c{c_idx:02d}",
                        hw,
                        gpu_info,
                        gemini_session=long_gemini_session,
                        prev_context_lines=all_global_lines[-5:] if all_global_lines else None,
                    )

                    if chunk_lines:
                        await build_dub_wav(
                            chunk_lines,
                            c_work,
                            chunk_cache,
                            chunk_dub,
                            hw,
                            vocals_path=vocals_path,
                            gpu_info=gpu_info,
                            video_path=chunk_video_proxy,
                            drama_stem=file_stem,
                        )
                    else:
                        print(f"  -> [Chunk {c_idx}/{num_chunks}] No dialogue lines -> writing silent dub track.")
                        sil = np.zeros((int(round(c_dur * 44100)), 2), dtype=np.float32)
                        sf.write(str(chunk_dub), sil, 44100, subtype="PCM_16")

                    save_script_cache(chunk_lines, chunk_lines_json)

            # Shift chunk timestamps to global timeline
            for ln in chunk_lines:
                shifted = ln.model_copy(deep=True)
                shifted.start_sec = round(max(0.0, c_start + float(ln.start_sec)), 3)
                shifted.end_sec = round(min(total_dur, c_start + float(ln.end_sec)), 3)
                if shifted.end_sec > shifted.start_sec:
                    all_global_lines.append(shifted)

            dub_chunk_entries.append((c_start, c_end, chunk_dub))
            bg_chunk_entries.append((c_start, c_end, chunk_bg))

    finally:
        await long_gemini_session.close()

    all_global_lines.sort(key=lambda x: x.start_sec)

    print(f"\n  -> [Stitching] {num_chunks} ပိုင်းလုံးကို အချိန်အတိအကျ ပြန်ဆက်နေပါသည်...")
    await asyncio.to_thread(
        stitch_chunk_wavs_streaming, dub_chunk_entries, total_dur, out_dub_wav, 44100, True
    )
    print(f"  -> Saved Stitched Dub WAV: {out_dub_wav}")

    await asyncio.to_thread(
        stitch_chunk_wavs_streaming, bg_chunk_entries, total_dur, out_bg_wav, 44100, False
    )
    print(f"  -> Saved Stitched BG WAV: {out_bg_wav}")

    blur_box = (
        await asyncio.to_thread(
            detect_chinese_subtitle_blur_box,
            video_path,
            vinfo,
            target_w,
            target_h,
            hw,
            all_global_lines,
            blur_settings,
        )
        if cfg.RENDER_FINAL_MP4
        else None
    )
    ass_margin_v = compute_ass_margin_v_for_blur_box(blur_box, target_w, target_h, blur_settings)

    save_clean_srt(all_global_lines, out_srt)
    print(f"  -> Saved Stitched SRT ({len(all_global_lines)} lines): {out_srt}")

    if cfg.EXPORT_NEON_HIGH_ASS or cfg.BURN_SUBTITLES_INTO_MP4:
        save_neon_high_ass(
            all_global_lines,
            out_ass,
            play_res_x=target_w,
            play_res_y=target_h,
            margin_v_override=ass_margin_v,
            font_size_override=blur_settings.get("font_size_override"),
        )
        print(f"  -> Saved Stitched Neon High ASS ({target_w}x{target_h}): {out_ass}")

    if cfg.RENDER_FINAL_MP4:
        await asyncio.to_thread(
            render_final_mp4,
            video_path,
            out_dub_wav,
            out_bg_wav,
            out_ass,
            out_mp4,
            vinfo,
            hw,
            blur_box,
            blur_settings,
            all_global_lines,
        )

    _print_final_outputs(
        file_stem, video_out_dir, out_mp4, out_srt, out_ass, out_dub_wav, out_bg_wav
    )

async def process_video(
    video_path: Path,
    hw: HardwareProfile,
    mode: Literal["short", "long", "auto"] = "auto",
) -> None:
    vinfo = probe_video_info(video_path, hw)
    if not vinfo["has_audio"]:
        raise RuntimeError(
            f"'{video_path.name}' ထဲမှာ Audio Track လုံးဝမပါပါ (Video-only ဖိုင်ဖြစ်နေပါသည်)။ "
            "အသံပါတဲ့ မူရင်းဗီဒီယိုဖိုင်ကို ပြန်ထည့်ပေးပါ။"
        )

    use_long = (mode == "long") or (
        mode == "auto" and float(vinfo["duration_sec"]) > cfg.LONG_CHUNK_MAX_SEC
    )
    if use_long:
        await process_long_video(video_path, hw, vinfo)
    else:
        await process_short_video(video_path, hw, vinfo)

async def main() -> None:
    load_runtime_config()
    cfg.INPUT_SHORT_DIR.mkdir(exist_ok=True)
    cfg.INPUT_LONG_DIR.mkdir(exist_ok=True)
    cfg.INPUT_DIR.mkdir(exist_ok=True)
    cfg.OUTPUT_DIR.mkdir(exist_ok=True)
    cfg.CACHE_DIR.mkdir(exist_ok=True)
    cfg.VOICE_REFS_DIR.mkdir(exist_ok=True)

    hw = detect_hardware_profile(cfg.BASE_DIR)

    video_exts = {".mp4", ".mov", ".mkv"}
    short_videos = sorted(
        p for p in cfg.INPUT_SHORT_DIR.iterdir() if p.is_file() and p.suffix.lower() in video_exts
    )
    long_videos = sorted(
        p for p in cfg.INPUT_LONG_DIR.iterdir() if p.is_file() and p.suffix.lower() in video_exts
    )
    legacy_videos = sorted(
        p for p in cfg.INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in video_exts
    )

    queue: list[tuple[Path, Literal["short", "long", "auto"]]] = []
    for v in short_videos:
        queue.append((v, "short"))
    for v in long_videos:
        queue.append((v, "long"))
    for v in legacy_videos:
        queue.append((v, "auto"))

    if not queue:
        print("ဗီဒီယိုဖိုင် မတွေ့သေးပါ! အောက်ပါဖိုဒါတွေထဲ ဗီဒီယိုထည့်ပြီး ပြန် Run ပါ-")
        print(f"  * ဗီဒီယိုအတိုများ (<=15 min) : {cfg.INPUT_SHORT_DIR}")
        print(f"  * ဗီဒီယိုအရှည်များ (1-2 hr)  : {cfg.INPUT_LONG_DIR}")
        return

    print(
        f"[Queue] Short={len(short_videos)} | Long={len(long_videos)} | Legacy(input_videos)={len(legacy_videos)}"
    )
    for video, v_mode in queue:
        try:
            await process_video(video, hw, mode=v_mode)
        except Exception as e:
            print(f"  [Error] Failed on {video.name}: {e}")

if __name__ == "__main__":
    asyncio.run(main())
