# -*- coding: utf-8 -*-
"""
Auto-Dub Modular auto-update (stdlib only).
At startup, checks GitHub for a newer version.txt; if newer, downloads the
repo zip and overwrites CODE files only. User files are NEVER touched:
  dub_config.json, blur_presets.json, START_BOTH.bat, venv/, voice_refs/,
  fonts/, cache/, input_videos/, input_short/, input_long/, output/
Any failure (offline, GitHub down) = keep current version and continue.
"""
import io
import os
import shutil
import sys
import time
import urllib.request
import zipfile

REPO = "JamesORgZ/auto-dub-modular"
RAW_VERSION = f"https://raw.githubusercontent.com/{REPO}/main/version.txt"
ZIP_URL = f"https://github.com/{REPO}/archive/refs/heads/main.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
PROTECTED_FILES = {
    "dub_config.json", "version.txt", "blur_presets.json",
    "START_BOTH.bat", "install_report.txt",
}
PROTECTED_DIRS = {
    "venv", "voice_refs", "fonts", "cache", "input_videos",
    "input_short", "input_long", "output", ".git", "__pycache__",
}
TIMEOUT = 12


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "AutoDubModular-Updater"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read()


def remote_version():
    """Newest version from two independent sources, max wins.

    raw.githubusercontent.com can be served stale by an intermediary
    cache; the GitHub API travels a different cache path, so ask both.
    """
    import base64
    import json as _json

    best = 0
    try:
        best = max(best, int(_get(f"{RAW_VERSION}?t={int(time.time())}").decode().strip() or 0))
    except Exception:
        pass
    try:
        doc = _json.loads(
            _get(f"https://api.github.com/repos/{REPO}/contents/version.txt?ref=main").decode()
        )
        best = max(best, int(base64.b64decode(doc["content"]).decode().strip() or 0))
    except Exception:
        pass
    if not best:
        raise RuntimeError("no version source reachable")
    return best


def local_version():
    try:
        with open(os.path.join(HERE, "version.txt")) as f:
            return int(f.read().strip() or 0)
    except Exception:
        return 0


def main():
    cur = local_version()
    try:
        remote = remote_version()
    except Exception:
        print(f"[update] check skipped (offline?) - current version {cur}")
        return 0
    if remote <= cur:
        print(f"[update] up to date (version {cur})")
        return 0
    print(f"[update] new version {remote} found (current {cur}) - downloading...")
    try:
        data = _get(ZIP_URL)
        zf = zipfile.ZipFile(io.BytesIO(data))
        names = zf.namelist()
        root_prefix = names[0].split("/")[0] + "/"
        count = 0
        for name in names:
            if name.endswith("/"):
                continue
            rel = name[len(root_prefix):] if name.startswith(root_prefix) else name
            if not rel or rel in PROTECTED_FILES:
                continue
            if rel.split("/")[0] in PROTECTED_DIRS:
                continue
            dest = os.path.join(HERE, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with zf.open(name) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
        with open(os.path.join(HERE, "version.txt"), "w") as f:
            f.write(str(remote))
        print(f"[update] updated to version {remote} ({count} files). "
              f"Your settings, voices, presets and videos were NOT touched.")
    except Exception as e:
        print(f"[update] update failed ({e}) - starting current version {cur} anyway")
    return 0


if __name__ == "__main__":
    sys.exit(main())
