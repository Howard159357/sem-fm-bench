"""README figures (scripts/make_readme_figs.py, scripts/readme_style.py): generated, complete, light + dark, small."""
from __future__ import annotations

import csv
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import make_readme_figs as rf  # noqa: E402
import readme_style as st  # noqa: E402

PAGES = [REPO / "README.md"] + sorted((REPO / "docs").glob("[0-9][0-9]_*.md"))   # home page + the docs/ pages
README = (REPO / "README.md").read_text(encoding="utf-8")
ALL = {p: p.read_text(encoding="utf-8") for p in PAGES}
ASSET_RE = re.compile(r'(?:src|srcset)="((?:docs/)?readme/)([A-Za-z0-9_]+)_(light|dark)\.(png|gif|svg)')


def test_headline_block_is_generated_and_current():
    assert rf.HEAD_BEGIN in README and rf.HEAD_END in README
    assert rf.write_headline(check=True), "run: python scripts/make_readme_figs.py charts"


def test_every_readme_asset_exists_in_both_themes():
    refs = {(p, m) for p, t in ALL.items() for m in ASSET_RE.findall(t)}
    assert refs, "no page embeds docs/readme assets"
    for page, (prefix, name, _, ext) in refs:
        for theme in ("light", "dark"):
            assert (page.parent / prefix / f"{name}_{theme}.{ext}").is_file(), f"{page.name}: {name}_{theme}.{ext} missing"


def test_readme_uses_picture_for_theme_switch():
    for page, text in ALL.items():
        for prefix, name, theme, ext in set(ASSET_RE.findall(text)):
            if theme == "dark":
                assert f'srcset="{prefix}{name}_dark.{ext}"' in text, (page.name, name)
                assert f'src="{prefix}{name}_light.{ext}"' in text, (page.name, name)


def test_animations_are_small_and_animated():
    from PIL import Image

    gifs = sorted((REPO / "docs" / "readme").glob("*.gif"))
    assert gifs
    for g in gifs:
        assert g.stat().st_size < st.ANIM_MAX_BYTES, g.name
        with Image.open(g) as im:
            assert getattr(im, "n_frames", 1) > 1, g.name


def test_svgs_are_wellformed_and_accessible():
    for p in (REPO / "docs" / "readme").glob("*.svg"):
        root = ET.parse(p).getroot()
        assert root.tag.endswith("svg")
        assert root.find("{http://www.w3.org/2000/svg}title") is not None, p.name


def test_no_miic_images_in_readme_assets():
    names = {p.name.lower() for p in (REPO / "docs" / "readme").iterdir()}
    image_like = [n for n in names if "miic" in n and not n.startswith(("miic_density", "miic_examples"))]
    assert not image_like, image_like          # MIIC (CC BY-NC 4.0): charts, plus the single credited example figure
    data_licence = (REPO / "LICENSE-DATA").read_text(encoding="utf-8")
    for page, text in ALL.items():             # the one MIIC image figure carries its own licence (page + LICENSE-DATA)
        flat = text.replace("\r\n", "\n")
        for m in re.finditer(r"miic_examples_light\.png[^\n]*\n</picture>\n<sub>(.*?)</sub>", flat, re.S):
            assert "CC BY-NC 4.0" in m.group(1) and "LICENSE-DATA" in m.group(1), page.name
            assert "miic_examples" in data_licence and "CC BY-NC 4.0" in data_licence
    assert any("miic_examples" in t for t in ALL.values())


def test_ci_overlap_wording():
    from eval import MeanCI

    a, b = MeanCI(0.90, 0.01, 0, 3), MeanCI(0.85, 0.01, 0, 3)
    assert rf.compare(a, b) == "higher" and rf.compare(b, a) == "lower"
    assert rf.compare(a, MeanCI(0.885, 0.01, 0, 3)) == "comparable"


def test_every_backbone_in_the_csvs_has_a_colour_slot():
    seen = set()
    for name in ("segmentation.csv", "noise_grid.csv", "anomaly_miic.csv"):
        with open(REPO / "results" / "raw_csv" / name, newline="", encoding="utf-8") as f:
            seen |= {r["backbone"] for r in csv.DictReader(f)}
    assert seen <= set(st.BACKBONE_SLOT), seen - set(st.BACKBONE_SLOT)
    assert len({v[0] for k, v in st.BACKBONE_SLOT.items()}) == len(st.BACKBONE_SLOT)


def test_inject_headline_keeps_line_endings():
    text = "a\r\n" + rf.HEAD_BEGIN + "\r\nold\r\n" + rf.HEAD_END + "\r\nb\r\n"
    out = rf.inject_headline(text, "x\ny\n")
    assert "old" not in out and "x\r\ny\r\n" in out and "\n" not in out.replace("\r\n", "")
    with pytest.raises(ValueError):
        rf.inject_headline("no markers", "x")


def test_figures_use_the_checkpoint_of_the_reported_numbers():
    """make_readme_figs.checkpoint_of gives every main run the checkpoint its CSV row was scored with (last.pt for 1, 4
    and 10 labels, best.pt for all labels, none for zero-shot), and so does every run a figure draws. Until 2026-12-12
    the rule was `"_full_" in run`, which also matches full fine-tuning: the 4-label runs of the docs/04 figure got
    best.pt."""
    with open(REPO / "results" / "raw_csv" / "segmentation.csv", newline="", encoding="utf-8") as f:
        main = {r["run_id"]: r for r in csv.DictReader(f) if not r.get("variant", "")}
    assert main
    for run, r in main.items():
        assert rf.SELECT_RULE[rf.checkpoint_of(r["shot"], r["adapt"])] == r["select_rule"], run
    drawn = [rf.ZS_RUN, rf.FT1_RUN, rf.FAIL_SAM2, rf.FAIL_CLIP] + [run for run, _, _ in rf.SHOT_RUNS + rf.PRETRAIN_RUNS]
    drawn += [f"{b}_{a}_full_s0" for b, a in rf.noise_anim_arms(rf.noise_stats())]
    for run in drawn:
        r = main[run]
        assert rf.SELECT_RULE[rf.checkpoint_of(r["shot"], r["adapt"])] == r["select_rule"], run
    for run, _, _ in rf.PRETRAIN_RUNS:
        assert main[run]["shot"] == "4" and rf.checkpoint_of(main[run]["shot"], main[run]["adapt"]) == "last.pt"
        assert "_full_" in run                                  # what the old name test caught by mistake
    import inspect

    assert '"_full_"' not in inspect.getsource(rf.Predictor)             # the name test is left only to read
    assert '"_full_" in run' in inspect.getsource(rf._legacy_checkpoint)   # cache files written before the fix


def test_pretrain_figure_is_drawn_from_last_pt_and_matches_the_csv():
    """docs/04 figure: the six cached masks were predicted from last.pt, their IoUs are the per-image values of the
    report (results/raw_csv/per_image, main rows), so the tags on the figure (two decimals) are too; the alt text's
    comparison holds for those values. Skipped where the mask cache or the dataset is not on this machine."""
    from semfm_paths import RUNS

    cache = RUNS / "readme_cache"
    try:
        sys.path.insert(0, str(REPO / "data"))
        from carinthia import load_index, load_pair

        import make_qual_figs as q

        index = load_index()
        items = [q.select_images(index)[c] for c in rf.HERO_CLASSES]
        pairs = {it.image_id: load_pair(it) for it in items}
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"no dataset: {e}")
    import numpy as np

    tags = {}
    for run, _, _ in rf.PRETRAIN_RUNS:
        with open(REPO / "results" / "raw_csv" / "per_image" / f"{run}.csv", newline="", encoding="utf-8") as f:
            per = {r["image"]: float(r["iou"]) for r in csv.DictReader(f)}
        for it in items:
            p = cache / f"{run}__{it.image_id}__clean.npz"
            if not p.is_file():
                pytest.skip(f"no mask cache: {p.name}")
            with np.load(p) as z:
                assert str(z["ck"]) == "last.pt", p.name
                m = np.unpackbits(z["m"])[: z["n"]].reshape(z["shape"]).astype(bool)
            v = rf._iou(m, pairs[it.image_id][1])
            assert abs(v - per[it.image_id]) < 0.002, (run, it.image_id, v, per[it.image_id])
            assert f"{v:.2f}" == f"{per[it.image_id]:.2f}", (run, it.image_id)
            tags[(run.split("_full_ft")[0], it.cls)] = per[it.image_id]
    assert [f"{tags[('imagenet_vitb16', c)]:.2f}" for c in rf.HERO_CLASSES] == ["0.70", "0.93", "0.97"]
    assert [f"{tags[('mae_carinthia', c)]:.2f}" for c in rf.HERO_CLASSES] == ["0.67", "0.86", "0.97"]
    page = ALL[REPO / "docs" / "04_q2_in_domain_pretraining.md"]
    assert "the MAE (Carinthia) row has the lower IoU on the class-1 and class-3 images" in page
    assert all(tags[("mae_carinthia", c)] < tags[("imagenet_vitb16", c)] for c in ("1", "3"))
    seg = rf.seg_stats("iou_macro")                             # the row titles
    assert [f"{seg[(b, 'full_ft')]['4'].mean:.2f}" for b in ("imagenet_vitb16", "mae_carinthia")] == ["0.82", "0.75"]
