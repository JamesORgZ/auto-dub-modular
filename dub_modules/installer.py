"""
Smart Self-Healing Installer & Verifier for Myanmar AI Auto-Dubbing (Modular Edition)
-------------------------------------------------------------------------------------
- Checks every dependency before installing (skips already-working packages fast)
- If Method 1 fails, automatically retries via fallback methods (binary wheels, mirrors,
  alternative packages like opencv-python-headless, CUDA -> older CUDA -> CPU PyTorch,
  demucs --no-deps + sub-deps, system Chrome fallback, portable FFmpeg download)
- Verifies EVERY component via real import/binary checks
- Prints a clean final list of Installed (OK) vs Fallback-Installed vs Failed items
  and saves `install_report.txt`
"""

from __future__ import annotations

import importlib
import io
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = BASE_DIR / "install_report.txt"

MIRROR_TSINGHUA = "https://pypi.tuna.tsinghua.edu.cn/simple"
MIRROR_ALIYUN = "https://mirrors.aliyun.com/pypi/simple/"

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


@dataclass
class InstallResult:
    name: str
    required: bool
    status: str  # "OK", "FALLBACK_OK", "SKIPPED", "FAILED"
    version: str = "-"
    method: str = ""
    note: str = ""


def _run(
    cmd: list[str],
    env: Optional[dict[str, str]] = None,
    timeout: int = 900,
) -> tuple[int, str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=merged_env,
            timeout=timeout,
        )
        tail = "\n".join((proc.stdout or "").strip().splitlines()[-8:])
        return proc.returncode, tail
    except subprocess.TimeoutExpired:
        return 124, "Timed out"
    except Exception as e:
        return 1, str(e)


def _pip_cmd(*args: str) -> list[str]:
    return [sys.executable, "-m", "pip", "install", "--no-input", *args]


def _check_import(import_name: str) -> tuple[bool, str]:
    try:
        importlib.invalidate_caches()
        mod = importlib.import_module(import_name)
        ver = str(
            getattr(mod, "__version__", "")
            or getattr(mod, "VERSION", "")
            or "installed"
        )
        return True, ver
    except Exception:
        return False, "-"


def _has_nvidia_gpu() -> tuple[bool, str]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return False, ""
    rc, out = _run([nvsmi, "--query-gpu=name", "--format=csv,noheader"], timeout=10)
    if rc == 0 and out.strip():
        return True, out.strip().splitlines()[0].strip()
    return False, ""


def _has_real_chrome() -> Optional[str]:
    if os.name != "nt":
        return shutil.which("google-chrome")
    cands = [
        Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
        / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)"))
        / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Google/Chrome/Application/chrome.exe",
    ]
    for p in cands:
        if p.exists():
            return str(p)
    return None


def _find_ffmpeg() -> Optional[str]:
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    cands = [
        BASE_DIR / exe,
        BASE_DIR / "bin" / exe,
        BASE_DIR / "ffmpeg" / "bin" / exe,
        Path("C:/ffmpeg/bin") / exe,
    ]
    for c in cands:
        if c.exists():
            return str(c)
    found = shutil.which("ffmpeg") or shutil.which(exe)
    if found:
        return found
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            wg = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
            if wg.exists():
                for hit in wg.rglob(exe):
                    return str(hit)
    return None


def _try_methods(
    label: str,
    methods: list[tuple[str, Callable[[], tuple[bool, str]]]],
    verify_fn: Callable[[], tuple[bool, str]],
    required: bool = True,
) -> InstallResult:
    ok_pre, ver_pre = verify_fn()
    if ok_pre:
        print(f"  [ALREADY OK] {label} ({ver_pre})")
        return InstallResult(label, required, "OK", ver_pre, "Already installed")

    last_err = ""
    for idx, (m_name, fn) in enumerate(methods, start=1):
        print(f"  -> Installing {label} [Method {idx}/{len(methods)}: {m_name}]...")
        ok_run, detail = fn()
        ok_ver, ver = verify_fn()
        if ok_ver:
            status = "OK" if idx == 1 else "FALLBACK_OK"
            tag = "OK" if idx == 1 else f"FALLBACK OK (Method {idx})"
            print(f"     [{tag}] {label} ({ver}) via {m_name}")
            return InstallResult(label, required, status, ver, m_name)
        last_err = (detail or "").strip().splitlines()[-1] if detail else "Import check failed"
        print(f"     [Retry] Method {idx} failed ({last_err[:110]})")

    print(f"  [FAILED] {label} -> All {len(methods)} methods failed!")
    return InstallResult(label, required, "FAILED", "-", "All methods failed", last_err[:140])


def install_pip_package(
    display_name: str,
    pip_spec: str,
    import_name: str,
    required: bool = True,
    alt_pip_specs: Optional[list[tuple[str, list[str]]]] = None,
) -> InstallResult:
    methods: list[tuple[str, Callable[[], tuple[bool, str]]]] = [
        (
            "PyPI Default (prefer-binary)",
            lambda: _wrap_rc(_run(_pip_cmd("--prefer-binary", pip_spec))),
        ),
        (
            "Tsinghua Mirror",
            lambda: _wrap_rc(
                _run(
                    _pip_cmd(
                        "--prefer-binary",
                        "-i",
                        MIRROR_TSINGHUA,
                        "--trusted-host",
                        "pypi.tuna.tsinghua.edu.cn",
                        pip_spec,
                    )
                )
            ),
        ),
        (
            "Aliyun Mirror (no-cache)",
            lambda: _wrap_rc(
                _run(
                    _pip_cmd(
                        "--no-cache-dir",
                        "--prefer-binary",
                        "-i",
                        MIRROR_ALIYUN,
                        "--trusted-host",
                        "mirrors.aliyun.com",
                        pip_spec,
                    )
                )
            ),
        ),
    ]
    if alt_pip_specs:
        for alt_label, alt_args in alt_pip_specs:
            methods.append(
                (alt_label, lambda a=alt_args: _wrap_rc(_run(_pip_cmd(*a))))
            )

    return _try_methods(
        display_name,
        methods,
        verify_fn=lambda: _check_import(import_name),
        required=required,
    )


def _wrap_rc(res: tuple[int, str]) -> tuple[bool, str]:
    return res[0] == 0, res[1]


def install_pytorch() -> InstallResult:
    def _verify_torch() -> tuple[bool, str]:
        ok_t, ver_t = _check_import("torch")
        ok_a, _ = _check_import("torchaudio")
        if ok_t and ok_a:
            try:
                import torch  # type: ignore

                cuda_s = f"CUDA {torch.version.cuda}" if torch.cuda.is_available() else "CPU"
                return True, f"{ver_t} ({cuda_s})"
            except Exception:
                return True, ver_t
        return False, "-"

    has_gpu, gpu_name = _has_nvidia_gpu()
    methods: list[tuple[str, Callable[[], tuple[bool, str]]]] = []

    if has_gpu:
        print(f"  [GPU Detected] {gpu_name} -> PyTorch CUDA ကို ဦးစားပေး သွင်းပါမည်")
        for tag, url in (
            ("PyTorch CUDA 12.4", "https://download.pytorch.org/whl/cu124"),
            ("PyTorch CUDA 12.1", "https://download.pytorch.org/whl/cu121"),
            ("PyTorch CUDA 11.8", "https://download.pytorch.org/whl/cu118"),
        ):
            methods.append(
                (
                    tag,
                    lambda u=url: _wrap_rc(
                        _run(_pip_cmd("torch", "torchaudio", "--index-url", u), timeout=1800)
                    ),
                )
            )
    else:
        print("  [CPU Mode] NVIDIA GPU မတွေ့၍ PyTorch CPU Version သွင်းပါမည် (3060 GPU Server ဆီ ချိတ်သုံးနိုင်သည်)")

    methods.append(
        (
            "PyTorch CPU Wheel",
            lambda: _wrap_rc(
                _run(
                    _pip_cmd(
                        "torch",
                        "torchaudio",
                        "--index-url",
                        "https://download.pytorch.org/whl/cpu",
                    ),
                    timeout=1800,
                )
            ),
        )
    )
    methods.append(
        (
            "PyTorch Default PyPI",
            lambda: _wrap_rc(_run(_pip_cmd("torch", "torchaudio"), timeout=1800)),
        )
    )

    return _try_methods("torch + torchaudio", methods, _verify_torch, required=True)


def install_demucs() -> InstallResult:
    def _demucs_nodeps() -> tuple[bool, str]:
        sub_deps = ["dora-search", "einops", "julius", "openunmix", "pyyaml", "tqdm"]
        _run(_pip_cmd("--prefer-binary", *sub_deps))
        rc, out = _run(_pip_cmd("--no-deps", "demucs"))
        return rc == 0, out

    def _demucs_nodeps_mirror() -> tuple[bool, str]:
        sub_deps = ["dora-search", "einops", "julius", "openunmix", "pyyaml", "tqdm"]
        _run(
            _pip_cmd(
                "--prefer-binary",
                "-i",
                MIRROR_TSINGHUA,
                "--trusted-host",
                "pypi.tuna.tsinghua.edu.cn",
                *sub_deps,
            )
        )
        rc, out = _run(
            _pip_cmd(
                "--no-deps",
                "-i",
                MIRROR_TSINGHUA,
                "--trusted-host",
                "pypi.tuna.tsinghua.edu.cn",
                "demucs",
            )
        )
        return rc == 0, out

    methods: list[tuple[str, Callable[[], tuple[bool, str]]]] = [
        ("PyPI Default", lambda: _wrap_rc(_run(_pip_cmd("--prefer-binary", "demucs")))),
        (
            "Tsinghua Mirror",
            lambda: _wrap_rc(
                _run(
                    _pip_cmd(
                        "--prefer-binary",
                        "-i",
                        MIRROR_TSINGHUA,
                        "--trusted-host",
                        "pypi.tuna.tsinghua.edu.cn",
                        "demucs",
                    )
                )
            ),
        ),
        ("Fallback (--no-deps + pure deps)", _demucs_nodeps),
        ("Fallback Mirror (--no-deps + pure deps)", _demucs_nodeps_mirror),
    ]
    return _try_methods(
        "demucs (Vocal Remover)",
        methods,
        verify_fn=lambda: _check_import("demucs"),
        required=True,
    )


def install_playwright_browser() -> InstallResult:
    chrome_path = _has_real_chrome()

    def _verify_browser() -> tuple[bool, str]:
        ok_pw, _ = _check_import("playwright")
        if not ok_pw:
            return False, "-"
        # Check if Playwright chromium binary exists
        try:
            from playwright.sync_api import sync_playwright  # type: ignore

            with sync_playwright() as p:
                exe = Path(p.chromium.executable_path)
                if exe.exists():
                    return True, "Playwright Chromium"
        except Exception:
            pass
        return False, "-"

    ok_now, ver_now = _verify_browser()
    if ok_now:
        print(f"  [ALREADY OK] Playwright Browser ({ver_now})")
        return InstallResult("Playwright Browser", True, "OK", ver_now, "Already installed")

    methods: list[tuple[str, Callable[[], tuple[bool, str]]]] = [
        (
            "playwright install chromium",
            lambda: _wrap_rc(
                _run([sys.executable, "-m", "playwright", "install", "chromium"], timeout=900)
            ),
        ),
        (
            "Playwright Mirror (npmmirror)",
            lambda: _wrap_rc(
                _run(
                    [sys.executable, "-m", "playwright", "install", "chromium"],
                    env={"PLAYWRIGHT_DOWNLOAD_HOST": "https://npmmirror.com/mirrors/playwright/"},
                    timeout=900,
                )
            ),
        ),
    ]

    res = _try_methods("Playwright Browser", methods, _verify_browser, required=True)
    if res.status == "FAILED" and chrome_path:
        print(f"  [FALLBACK OK] System Chrome တွေ့ရှိ၍ Chrome ကိုပဲ တိုက်ရိုက်သုံးပါမည် ({chrome_path})")
        return InstallResult(
            "Playwright Browser",
            True,
            "FALLBACK_OK",
            "System Chrome",
            "Fallback: Installed Google Chrome",
        )
    return res


def install_ffmpeg() -> InstallResult:
    def _verify_ff() -> tuple[bool, str]:
        ff = _find_ffmpeg()
        if not ff:
            return False, "-"
        rc, out = _run([ff, "-version"], timeout=10)
        if rc == 0 and out.strip():
            first = out.strip().splitlines()[0]
            parts = first.split()
            ver = parts[2] if len(parts) >= 3 else "ok"
            return True, ver
        return False, "-"

    def _download_portable_ffmpeg() -> tuple[bool, str]:
        url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
        try:
            dest_zip = BASE_DIR / "_ffmpeg_dl.zip"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                dest_zip.write_bytes(resp.read())
            ff_bin_dir = BASE_DIR / "ffmpeg" / "bin"
            ff_bin_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, "r") as zf:
                for member in zf.namelist():
                    low = member.lower()
                    if low.endswith(("/ffmpeg.exe", "/ffprobe.exe")):
                        target = ff_bin_dir / Path(member).name
                        target.write_bytes(zf.read(member))
            dest_zip.unlink(missing_ok=True)
            if (ff_bin_dir / "ffmpeg.exe").exists():
                return True, f"Extracted to {ff_bin_dir}"
            return False, "ffmpeg.exe not found in archive"
        except Exception as e:
            return False, str(e)

    methods: list[tuple[str, Callable[[], tuple[bool, str]]]] = []
    if shutil.which("winget"):
        methods.append(
            (
                "WinGet (Gyan.FFmpeg)",
                lambda: _wrap_rc(
                    _run(
                        [
                            "winget",
                            "install",
                            "--id",
                            "Gyan.FFmpeg",
                            "-e",
                            "--accept-source-agreements",
                            "--accept-package-agreements",
                        ],
                        timeout=600,
                    )
                ),
            )
        )
    methods.append(("Portable ZIP -> ./ffmpeg/bin/", _download_portable_ffmpeg))

    return _try_methods("FFmpeg + FFprobe", methods, _verify_ff, required=True)


def ensure_project_folders() -> None:
    for d in (
        "input_short",
        "input_long",
        "input_videos",
        "output",
        "cache",
        "voice_refs",
        "fonts",
    ):
        (BASE_DIR / d).mkdir(parents=True, exist_ok=True)


def upgrade_pip() -> None:
    print("\n[Step 1] Checking & upgrading pip...")
    rc, _ = _run([sys.executable, "-m", "pip", "install", "--upgrade", "pip", "--no-input"], timeout=180)
    if rc != 0:
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "pip",
                "--no-input",
                "-i",
                MIRROR_TSINGHUA,
                "--trusted-host",
                "pypi.tuna.tsinghua.edu.cn",
            ],
            timeout=180,
        )


def print_and_save_summary(results: list[InstallResult]) -> int:
    ok_list = [r for r in results if r.status == "OK"]
    fb_list = [r for r in results if r.status == "FALLBACK_OK"]
    fail_list = [r for r in results if r.status == "FAILED"]

    lines: list[str] = []
    lines.append("")
    lines.append("========================================================================")
    lines.append("                  INSTALLATION SUMMARY / သွင်းပြီးစာရင်း")
    lines.append("========================================================================")
    lines.append(f"Project Folder : {BASE_DIR}")
    lines.append(f"Python         : {sys.version.split()[0]} ({sys.executable})")
    lines.append(f"Total Checked  : {len(results)} | OK: {len(ok_list)} | Fallback OK: {len(fb_list)} | Failed: {len(fail_list)}")
    lines.append("------------------------------------------------------------------------")

    lines.append("\n[SUCCESSFULLY INSTALLED / သွင်းအောင်မြင်သော List]")
    idx = 1
    for r in ok_list + fb_list:
        tag = "OK" if r.status == "OK" else "FALLBACK OK"
        lines.append(f"  {idx:2d}. [{tag:11s}] {r.name:26s} | {r.version:18s} | {r.method}")
        idx += 1

    if fail_list:
        lines.append("\n[FAILED / မအောင်မြင်သော List]")
        for i, r in enumerate(fail_list, start=1):
            req_tag = "REQUIRED" if r.required else "OPTIONAL"
            lines.append(f"  {i:2d}. [FAILED-{req_tag}] {r.name:24s} | {r.note}")
    else:
        lines.append("\n[ALL GOOD!] လိုအပ်တဲ့ Package များအားလုံး 100% သွင်းအောင်မြင်ပါပြီ!")

    lines.append("\n[READY TO USE / အသုံးပြုရန်]")
    lines.append("  * Web App ဖွင့်သုံးရန်     -> run_web_app.bat ကို နှစ်ချက်နှိပ်ပါ (အလွယ်ဆုံး!)")
    lines.append("  * Dubbing စ run ရန်      -> run_dub.bat ကို နှစ်ချက်နှိပ်ပါ")
    lines.append("  * Blur Box ချိန်ရန်       -> run_blur_tuner.bat ကို နှစ်ချက်နှိပ်ပါ")
    lines.append("  * ဗီဒီယိုအတို ထည့်ရန်     -> input_short\\")
    lines.append("  * ဗီဒီယိုအရှည် ထည့်ရန်    -> input_long\\")
    lines.append("========================================================================")

    report_text = "\n".join(lines) + "\n"
    print(report_text)
    try:
        REPORT_PATH.write_text(report_text, encoding="utf-8")
        print(f"Saved report -> {REPORT_PATH.name}")
    except Exception:
        pass

    req_failed = [r for r in fail_list if r.required]
    return 1 if req_failed else 0


def main() -> int:
    print("========================================================================")
    print("  Myanmar AI Auto-Dubbing (Modular Edition) — Smart Dependency Installer")
    print("========================================================================")
    print(f"Folder : {BASE_DIR}")
    print(f"Python : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")

    ensure_project_folders()
    upgrade_pip()

    results: list[InstallResult] = []

    print("\n[Step 2] Installing Core Python Libraries...")
    results.append(install_pip_package("numpy", "numpy", "numpy", required=True))
    results.append(install_pip_package("soundfile", "soundfile", "soundfile", required=True))
    results.append(install_pip_package("pydantic (>=2)", "pydantic>=2.0", "pydantic", required=True))
    results.append(install_pip_package("edge-tts", "edge-tts", "edge_tts", required=True))
    results.append(install_pip_package("playwright", "playwright", "playwright", required=True))

    print("\n[Step 3] Installing PyTorch & Demucs (Vocal Removal)...")
    results.append(install_pytorch())
    results.append(install_demucs())

    print("\n[Step 4] Installing Visual Blur Tuner Libraries (Pillow & OpenCV)...")
    results.append(install_pip_package("Pillow (PIL)", "pillow", "PIL", required=False))
    results.append(
        install_pip_package(
            "OpenCV (cv2)",
            "opencv-python",
            "cv2",
            required=False,
            alt_pip_specs=[
                ("Fallback: opencv-python-headless", ["--prefer-binary", "opencv-python-headless"]),
                (
                    "Fallback Mirror: opencv-python-headless",
                    [
                        "--prefer-binary",
                        "-i",
                        MIRROR_TSINGHUA,
                        "--trusted-host",
                        "pypi.tuna.tsinghua.edu.cn",
                        "opencv-python-headless",
                    ],
                ),
            ],
        )
    )

    print("\n[Step 5] Checking Playwright Browser & FFmpeg...")
    results.append(install_playwright_browser())
    results.append(install_ffmpeg())

    print("\n[Step 6] Verifying Myanmar AI Dubbing project modules...")
    sys.path.insert(0, str(BASE_DIR))
    ok_app, ver_app = _check_import("dub_modules.gemini_web")
    ok_rend, _ = _check_import("dub_modules.video_render")
    if ok_app and ok_rend:
        results.append(InstallResult("Project Core Modules", True, "OK", "Ready", "Import verified"))
    else:
        results.append(
            InstallResult("Project Core Modules", True, "FAILED", "-", "Import check", "Missing core dependency")
        )

    return print_and_save_summary(results)


if __name__ == "__main__":
    raise SystemExit(main())
