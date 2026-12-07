"""scripts/readme_style.py — the one place that defines how README figures look (palette, type, sizes, themes).

Every README figure and animation (scripts/make_readme_figs.py) is drawn twice, once per theme, from these tokens;
Change a value here, rerun the script.

    from readme_style import THEMES, backbone_color, use_theme, save_pair
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "docs" / "readme"

# --------------------------------------------------------------------------- palette
# Categorical slots (validated: dataviz reference palette, adjacent-pair CVD dE >= 8.4 in both modes). A backbone keeps
# its slot in every figure of every repository; never re-order by rank. Light slots aqua / yellow / magenta are
# below 3:1 on a light surface, so every chart that uses them carries direct labels and a table in the README.
BACKBONE_SLOT = {                     # name -> (light, dark)
    "imagenet_vitb16": ("#2a78d6", "#3987e5"),   # 1 blue
    "dinov2_vitb14": ("#eb6834", "#d95926"),     # 2 orange
    "dinov3_vitb16": ("#1baf7a", "#199e70"),     # 3 aqua
    "clip_vitb16": ("#eda100", "#c98500"),       # 4 yellow
    "sam2_hiera_l": ("#e87ba4", "#d55181"),      # 5 magenta
    "mae_carinthia": ("#008300", "#008300"),     # 6 green
    "resnet50": ("#6b6a66", "#9a9994"),          # neutral: supervised CNN reference
    "sauvola": ("#9a9994", "#6b6a66"),           # neutral: classical baseline
}
# One name per model and per method, the same as in the tables and on the documentation pages
# (results/make_leaderboard.py; tests/test_figure_names.py keeps them in step). Sizes and versions such as
# "ViT-B/16" or "SAM2.1 Hiera-L" are given once, on docs/02_models_and_terms.md, not in the figures.
BACKBONE_LABEL = {"imagenet_vitb16": "ViT (ImageNet)", "dinov2_vitb14": "DINOv2", "dinov3_vitb16": "DINOv3",
                  "clip_vitb16": "CLIP", "sam2_hiera_l": "SAM2", "mae_carinthia": "MAE (Carinthia)",
                  "resnet50": "ResNet-50 + UPerNet", "sauvola": "Sauvola"}
ADAPT_LABEL = {"linear_head": "linear head", "lora": "LoRA", "encoder_ft": "encoder fine-tuning",
               "full_ft": "full fine-tuning", "zero_shot": "zero-shot", "none": "", "knn_frozen": "no training"}
# Secondary encoding: the adaptation method is a line style + marker, never a second colour.
ADAPT_STYLE = {"linear_head": dict(ls="-", marker="o"), "lora": dict(ls="--", marker="s"),
               "encoder_ft": dict(ls="-", marker="^"), "full_ft": dict(ls=":", marker="D"),
               "zero_shot": dict(ls="none", marker="x"), "none": dict(ls="none", marker="+")}

# Image overlays (qualitative figures and animations; same as scripts/make_qual_figs.py).
GT_COLOR = "#1baf7a"                  # ground-truth outline
PRED_COLOR = "#eb6834"                # prediction fill, alpha PRED_ALPHA
PRED_ALPHA = 0.55

# --------------------------------------------------------------------------- themes
# Surfaces match GitHub's page backgrounds, so raster images (GIF has no alpha) sit flush on the page. Charts are
# saved with this surface too (not transparent), which keeps anti-aliased text edges clean in both themes.
THEMES = {
    "light": dict(surface="#ffffff", panel="#f6f8fa", ink="#1f2328", ink2="#59636e", muted="#818b98",
                  grid="#d1d9e0", rule="#d1d9e0", accent="#0969da", good="#1a7f37", bad="#d1242f"),
    "dark": dict(surface="#0d1117", panel="#151b23", ink="#f0f6fc", ink2="#9198a1", muted="#656c76",
                 grid="#3d444d", rule="#3d444d", accent="#4493f8", good="#3fb950", bad="#f85149"),
}
FONT = ["DejaVu Sans"]                # bundled with matplotlib: identical rendering on every machine
SVG_FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"

# --------------------------------------------------------------------------- sizes
DPI = 200                             # PNG pixel density (README shows them at <= 900 css px, so 2x on retina)
CHART_W, CHART_H = 7.2, 3.8           # inches: one full-width chart
FS_TITLE, FS_LABEL, FS_TICK, FS_NOTE = 11.5, 9.5, 8.5, 8.0   # pt
LW_DATA, LW_CI, LW_AXIS = 2.0, 1.0, 0.8                     # line widths (pt)
MARKER = 6.5                          # marker size (pt)
CI_ALPHA = 0.12                       # CI band opacity
ANIM_FRAME_MS = 900                   # default frame time; the last frame holds ANIM_HOLD_MS
ANIM_HOLD_MS = 2400
ANIM_MAX_BYTES = 4_000_000            # every animation must stay below this (tests check it)


def backbone_color(name: str, theme: str) -> str:
    light, dark = BACKBONE_SLOT[name]
    return light if theme == "light" else dark


def arm_label(backbone: str, adapt: str) -> str:
    a = ADAPT_LABEL.get(adapt, adapt)
    return f"{BACKBONE_LABEL.get(backbone, backbone)}, {a}" if a else BACKBONE_LABEL.get(backbone, backbone)


def use_theme(theme: str) -> dict:
    """Set matplotlib rcParams for `theme`; returns the theme's colour dict."""
    import matplotlib as mpl

    t = THEMES[theme]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": FS_LABEL,
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "axes.edgecolor": t["rule"], "axes.labelcolor": t["ink2"], "axes.titlecolor": t["ink"],
        "axes.titlesize": FS_TITLE, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.labelsize": FS_LABEL, "axes.linewidth": LW_AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": t["grid"], "grid.linewidth": 0.6, "grid.alpha": 0.7,
        "xtick.color": t["ink2"], "ytick.color": t["ink2"], "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 5, "ytick.major.pad": 5,
        "legend.frameon": False, "legend.fontsize": FS_NOTE, "legend.labelcolor": t["ink2"],
        "text.color": t["ink"], "lines.linewidth": LW_DATA, "lines.markersize": MARKER,
        "svg.fonttype": "path", "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.18,
        "svg.hashsalt": "sem-fm-bench", "path.simplify": True,
    })
    return t


def asset(name: str, theme: str, ext: str = "png") -> Path:
    """docs/readme/<name>_<theme>.<ext>"""
    ASSETS.mkdir(parents=True, exist_ok=True)
    return ASSETS / f"{name}_{theme}.{ext}"


def save_png(fig, name: str, theme: str) -> Path:
    """Deterministic PNG (no timestamp metadata)."""
    p = asset(name, theme)
    fig.savefig(p, metadata={"Software": None})
    return p
