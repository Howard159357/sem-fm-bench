"""Shared path helpers: resolve datasets / weights / runs from ../../semi_ai.env or env vars.

Expected directory layout (defaults; each root can be overridden by its environment variable):
    semi_ai/datasets/{carinthia,carinthia-s,miic,nist-detection-limits}
    semi_ai/weights/{sam2,dinov2,dinov3,clip,mae-carinthia}
    semi_ai/runs/sem-fm-bench
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SEMI_AI_ROOT_DEFAULT = REPO_ROOT.parents[1]  # semi_ai/


def _load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


_ENV = _load_env_file(SEMI_AI_ROOT_DEFAULT / "semi_ai.env")


def _get(name: str, default: Path) -> Path:
    v = os.environ.get(name) or _ENV.get(name)
    return Path(v) if v else default


SEMI_AI_ROOT = _get("SEMI_AI_ROOT", SEMI_AI_ROOT_DEFAULT)
DATASETS = _get("SEMI_AI_DATASETS", SEMI_AI_ROOT / "datasets")
WEIGHTS = _get("SEMI_AI_WEIGHTS", SEMI_AI_ROOT / "weights")
RUNS = _get("SEMI_AI_RUNS", SEMI_AI_ROOT / "runs") / "sem-fm-bench"

CARINTHIA = DATASETS / "carinthia"
CARINTHIA_S = DATASETS / "carinthia-s"
MIIC = DATASETS / "miic"
NIST_DETECTION_LIMITS = DATASETS / "nist-detection-limits"

if __name__ == "__main__":
    for k in ("SEMI_AI_ROOT", "DATASETS", "WEIGHTS", "RUNS", "CARINTHIA", "CARINTHIA_S", "MIIC", "NIST_DETECTION_LIMITS"):
        p = globals()[k]
        print(f"{k:22s} {p}  exists={p.exists()}")
