"""Figures print the same model and method names as the tables and the documentation pages.

One name per model and per method is defined in results/make_leaderboard.py (tables). The plotting scripts keep
their own copies so that they stay importable on their own; this test keeps the copies in step and checks that no
figure label goes back to an older spelling ("ViT-B/16", "Hiera-L", "FT", "fine-tune", "LoRA r8").
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "results"))
import make_leaderboard as lb  # noqa: E402
import make_readme_figs as rf  # noqa: E402
import plot_shot_curve as sc  # noqa: E402
import readme_style as st  # noqa: E402

OLD = re.compile(r"ViT-B|Hiera|\bFT\b|fine-tune\b|LoRA r\d|_vitb|_hiera|\bintensity\b")
METHODS = ("zero_shot", "linear_head", "lora", "encoder_ft", "full_ft")


def _literal(path: Path, name: str):
    """The value assigned to `name` at module level, read without importing the module (it would load torch)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path.name}")


def test_model_names_agree_everywhere():
    for key, name in st.BACKBONE_LABEL.items():
        assert name == lb._MODEL[key], f"readme_style {key}: {name!r} != tables {lb._MODEL[key]!r}"
    for key, name in sc.MODEL_NAME.items():
        assert name == lb._MODEL[key], f"plot_shot_curve {key}: {name!r} != tables {lb._MODEL[key]!r}"
    for key, name in rf.SHORT.items():
        if key in st.BACKBONE_LABEL:
            assert name == st.BACKBONE_LABEL[key]
    assert set(sc.MODEL_NAME) == set(st.BACKBONE_LABEL)


def test_method_names_agree_everywhere():
    for key in METHODS:
        assert st.ADAPT_LABEL[key] == lb._METHOD[key] == sc.METHOD_NAME[key]


def test_arm_labels_match_the_table_names():
    for arm, name in lb.ARM_NAME.items():
        if arm[1] == "none":
            continue
        assert st.arm_label(*arm) == name
        assert sc.arm_label(*arm) == name


def test_no_old_spelling_in_figure_labels():
    labels = list(st.BACKBONE_LABEL.values()) + list(st.ADAPT_LABEL.values()) + list(sc.MODEL_NAME.values()) \
        + list(sc.METHOD_NAME.values())
    scripts = REPO / "scripts"
    labels += [t for t, _ in _literal(scripts / "make_qual_figs.py", "COLS")]
    labels += [t for t, _ in _literal(scripts / "make_qual_figs.py", "FAIL_RUNS")]
    labels += [t for t, _ in _literal(scripts / "make_qual_clip.py", "COLS")]
    labels += list(_literal(scripts / "gradcam_check.py", "DISPLAY").values())
    labels += [t for _, t, _ in rf.PRETRAIN_RUNS] + [t for _, t, _ in rf.SHOT_RUNS]
    for s in labels:
        assert not OLD.search(s), f"old spelling in a figure label: {s!r}"


def test_gradcam_display_names_cover_every_row():
    keys = [m[0] for m in _literal(REPO / "scripts" / "gradcam_check.py", "MODELS")]
    assert set(keys) == set(_literal(REPO / "scripts" / "gradcam_check.py", "DISPLAY"))


def test_pipeline_diagram_uses_the_same_names():
    for theme in st.THEMES:
        text = st.asset("pipeline", theme, "svg").read_text(encoding="utf-8")
        shown = re.findall(r"<text[^>]*>([^<]+)</text>", text)
        for key in ("imagenet_vitb16", "dinov2_vitb14", "dinov3_vitb16", "clip_vitb16", "sam2_hiera_l", "mae_carinthia"):
            assert st.BACKBONE_LABEL[key] in shown, f"{theme}: {st.BACKBONE_LABEL[key]} missing"
        for key in ("lora", "encoder_ft", "full_ft"):
            assert st.ADAPT_LABEL[key] in shown, f"{theme}: {st.ADAPT_LABEL[key]} missing"
        assert not [s for s in shown if OLD.search(s)], [s for s in shown if OLD.search(s)]


def test_mae_loss_title_uses_the_model_name():
    src = (REPO / "backbones" / "mae" / "pretrain.py").read_text(encoding="utf-8")
    titles = [m for m in re.findall(r'set_title\(f?"([^"]*)"', src)]
    assert titles and all(st.BACKBONE_LABEL["mae_carinthia"] in t for t in titles), titles
    assert not [t for t in titles if OLD.search(t)], titles
