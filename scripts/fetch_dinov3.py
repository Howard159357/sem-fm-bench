"""scripts/fetch_dinov3.py — download the DINOv3 ViT-B/16 weights into ../../weights/dinov3 (never into the repo).

Needs a Hugging Face Read token with DINOv3 access in the environment variable HF_TOKEN (never written anywhere).
Windows PowerShell, when the variable is user-level and the shell predates it:
    $env:HF_TOKEN = [Environment]::GetEnvironmentVariable('HF_TOKEN','User')
    python scripts/fetch_dinov3.py
Prints the local path, each file's size and the safetensors sha256; the token value is never printed.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semfm_paths import WEIGHTS  # noqa: E402

REPO_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DEST = WEIGHTS / "dinov3" / "dinov3-vitb16-pretrain-lvd1689m"


def main() -> int:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        print("HF_TOKEN not set (user-level variable? inject it into this process first)")
        return 2
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import snapshot_download, whoami

    print("whoami:", whoami(token=tok)["name"])
    t0 = time.time()
    p = Path(snapshot_download(REPO_ID, local_dir=str(DEST), token=tok))
    print(f"downloaded {REPO_ID} -> {p} in {time.time() - t0:.0f}s")
    for f in sorted(p.iterdir()):
        if f.is_file():
            sha = hashlib.sha256(f.read_bytes()).hexdigest() if f.suffix == ".safetensors" else ""
            print(f"  {f.name:28s} {f.stat().st_size:>12,d} bytes {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
