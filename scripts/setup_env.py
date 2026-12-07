"""scripts/setup_env.py — set up / verify the per-repo conda env `sem-fm-bench` (Python 3.11, torch 2.11 cu128).

    python scripts/setup_env.py --create     # conda create + pip install both requirements files (idempotent)
    python scripts/setup_env.py --check      # import / CUDA / sam2 check inside the env (default action)
    python scripts/setup_env.py --fix-legacy-venv   # OLD .venv only: write the sitecustomize VC-runtime workaround

Every repo gets its own conda env (Anaconda base untouched):
    conda create -n sem-fm-bench python=3.11 vc14_runtime
    conda env config vars set -n sem-fm-bench PYTHONNOUSERSITE=1
    conda run -n sem-fm-bench python -m pip install -r requirements.txt
    SAM2_BUILD_CUDA=0 conda run -n sem-fm-bench python -m pip install --no-build-isolation --no-deps -r requirements-git.txt
PYTHONNOUSERSITE=1 keeps %APPDATA%\\Python\\Python311 (an old cv2 built for NumPy 1.x) from shadowing the env.
Calling the env's python.exe by absolute path bypasses `conda activate`, so this script sets the variable itself.

Legacy note: a `.venv` created from Anaconda base (`py -3.11 -m venv`) loads Anaconda's 2020 VC runtime (msvcp140
14.27) before System32's 14.4x and torch fails with WinError 1114 on c10.dll. `--fix-legacy-venv` writes a
sitecustomize.py that pre-loads the System32 runtime. Kept only for reference; the conda env needs nothing.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV_NAME = "sem-fm-bench"
WIN = sys.platform == "win32"
DEFAULT_ENV_PY = Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".conda" / "envs" / ENV_NAME / (
    "python.exe" if WIN else "bin/python")
LEGACY_VENV = REPO / ".venv"
VC_DLLS = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
           "concrt140.dll", "vcomp140.dll")
SITECUSTOMIZE = '''# Written by scripts/setup_env.py --fix-legacy-venv (SEM-FM-Bench). Legacy .venv only.
import ctypes as _ctypes, os as _os, sys as _sys
if _sys.platform == "win32":
    _sys32 = _os.path.join(_os.environ.get("SystemRoot", r"C:\\Windows"), "System32")
    for _n in %r:
        try:
            _ctypes.WinDLL(_os.path.join(_sys32, _n))
        except OSError:
            pass
''' % (VC_DLLS,)

CHECK_CODE = (
    "import sys, os, torch\n"
    "print('python', sys.version.split()[0], sys.executable)\n"
    "print('PYTHONNOUSERSITE', os.environ.get('PYTHONNOUSERSITE'), '| user site on path:',"
    " any('Roaming' in p and 'Python311' in p for p in sys.path))\n"
    "print('torch', torch.__version__, '| cuda', torch.version.cuda, '| cuda available', torch.cuda.is_available())\n"
    "if torch.cuda.is_available():\n"
    "    p = torch.cuda.get_device_properties(0); print('gpu', p.name, p.total_memory // 2**20, 'MiB')\n"
    "    x = torch.randn(256, 256, device='cuda') @ torch.randn(256, 256, device='cuda'); print('cuda matmul ok')\n"
    "import timm, open_clip, peft, hydra, pandas, numpy, scipy, skimage, sklearn\n"
    "print('timm', timm.__version__, '| open_clip', open_clip.__version__, '| peft', peft.__version__,"
    " '| hydra', hydra.__version__, '| pandas', pandas.__version__, '| numpy', numpy.__version__)\n"
    "import sam2; from sam2.build_sam import build_sam2; print('sam2 import ok')\n"
)


def env_vars() -> dict[str, str]:
    return {**os.environ, "PYTHONNOUSERSITE": "1"}


def run(cmd: list[str], **extra: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=REPO, env={**env_vars(), **extra})


def create(env_py: Path) -> None:
    conda = shutil.which("conda")
    if not conda:
        raise SystemExit("conda not found on PATH; open an Anaconda prompt or add conda to PATH")
    if not env_py.is_file():
        run([conda, "create", "-y", "-n", ENV_NAME, "python=3.11", "vc14_runtime"])
        run([conda, "env", "config", "vars", "set", "-n", ENV_NAME, "PYTHONNOUSERSITE=1"])
    run([str(env_py), "-m", "pip", "install", "-r", "requirements.txt"])
    run([str(env_py), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-r", "requirements-git.txt"],
        SAM2_BUILD_CUDA="0")


def check(env_py: Path) -> int:
    if not env_py.is_file():
        print(f"interpreter not found: {env_py} (run --create, or pass --python)")
        return 2
    print("+ import / CUDA check with", env_py)
    return subprocess.call([str(env_py), "-c", CHECK_CODE], cwd=REPO, env=env_vars())


def fix_legacy_venv() -> None:
    sp = LEGACY_VENV / ("Lib/site-packages" if WIN else "lib/python3.11/site-packages")
    if not sp.is_dir():
        print(f"no legacy venv at {LEGACY_VENV}; nothing to do")
        return
    (sp / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
    print(f"wrote {sp / 'sitecustomize.py'} (legacy workaround; prefer the conda env)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", type=Path, default=DEFAULT_ENV_PY, help=f"env interpreter (default {DEFAULT_ENV_PY})")
    ap.add_argument("--create", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fix-legacy-venv", action="store_true")
    a = ap.parse_args(argv)
    if a.fix_legacy_venv:
        fix_legacy_venv()
        return 0
    if a.create:
        create(a.python)
    return check(a.python)


if __name__ == "__main__":
    raise SystemExit(main())
