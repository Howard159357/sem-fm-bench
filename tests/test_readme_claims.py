"""Numbers and comparisons that are written by hand in the README and the docs/ pages (not inside a generated block).

Each test recomputes the claim from results/raw_csv/ and checks that the pages still contain the sentence that
states it. If the data change, the test fails and names the sentence to update."""
from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "results"))
import make_leaderboard as lb  # noqa: E402
import make_readme_figs as rf  # noqa: E402

RAW = REPO / "results" / "raw_csv"
pytestmark = pytest.mark.skipif(not (RAW / "segmentation.csv").exists(), reason="no results")
PAGES = [REPO / "README.md"] + sorted((REPO / "docs").glob("[0-9][0-9]_*.md"))
README = re.sub(r"\s+", " ", " ".join(p.read_text(encoding="utf-8") for p in PAGES))
WORDS = {7: "seven", 11: "eleven", 14: "14", 12: "12"}


def says(text: str) -> bool:
    return re.sub(r"\s+", " ", text) in README


def tied_with_best(stats: dict, higher_better: bool = True) -> set:
    best = max(stats, key=lambda k: stats[k].mean) if higher_better else min(stats, key=lambda k: stats[k].mean)
    return {k for k, m in stats.items() if rf.compare(m, stats[best]) == "comparable"}


def test_arm_counts():
    seg = rf.seg_stats("iou_macro")
    assert len(seg) == 14 and says("A comparison of 14 setups")
    assert len(rf.noise_stats()) == 12 and says("the 12 trained setups with all labels")
    assert len(rf.min_snr_stats()) == 11 and says("for eleven setups trained with all labels")


def test_full_shot_ties():
    full = {a: d["full"] for a, d in rf.seg_stats("iou_macro").items() if "full" in d}
    tied = tied_with_best(full)
    assert len(tied) == 7 and ("resnet50", "full_ft") in tied
    assert not any(ad == "linear_head" for _, ad in tied)
    assert says("With all labels, seven setups are comparable. One of them is ResNet-50")
    assert says("No setup with a linear head is comparable to the best once all labels are used")


def test_one_shot_ties_and_gain_to_full():
    seg = rf.seg_stats("iou_macro")
    one = {a: d["1"] for a, d in seg.items() if "1" in d}
    tied1 = tied_with_best(one)
    assert len(tied1) - 1 == 9 and len([a for a in tied1 if a[0] != "sam2_hiera_l"]) == 8
    assert says("9 other setups are comparable to it there, 8 of them from other models.")
    assert says("Highest average at 1 image per class, but 9 other setups are comparable, 8 of them from other models.")
    assert says("though with one labelled image per class 9 other setups were comparable.")
    ft = seg[("sam2_hiera_l", "encoder_ft")]
    assert rf.compare(ft["full"], ft["1"]) == "higher"
    assert says(f"SAM2 with encoder fine-tuning scores {ft['1'].mean:.2f}. With all labels it scores "
                f"{ft['full'].mean:.2f}, which is higher.")
    lo = seg[("sam2_hiera_l", "lora")]
    assert rf.compare(lo["full"], lo["1"]) == "comparable"
    assert says(f"For SAM2 with LoRA the same two scores are {lo['1'].mean:.2f} and {lo['full'].mean:.2f}, and their "
                "intervals overlap.")


def test_training_time():
    h = rf.train_hours()
    sam = (h[("sam2_hiera_l", "encoder_ft", "full")] + h[("sam2_hiera_l", "lora", "full")]) / 2
    assert says(f"one SAM2 training run took about {sam:.1f} GPU-hours")
    assert says(f"A DINOv2 run with LoRA took about {h[('dinov2_vitb14', 'lora', 'full')]:.1f} GPU-hours.")
    sam4 = min(h[("sam2_hiera_l", "encoder_ft", "4")], h[("sam2_hiera_l", "lora", "4")])
    pct = 100 * h[("dinov2_vitb14", "lora", "4")] / sam4
    assert says(f"there a DINOv2 run with LoRA took about {pct:.0f} % of the GPU time of a SAM2 run")
    assert says(f"one training run took about {pct:.0f}% of the GPU time of a SAM2 run")


def test_sam2_highest_mean_and_above_zero_shot():
    seg = rf.seg_stats("iou_macro")
    for s in rf.SHOTS:
        best = max((a for a in seg if s in seg[a]), key=lambda a: seg[a][s].mean)
        assert best[0] == "sam2_hiera_l", (s, best)
    zs, ft1 = seg[("sam2_hiera_l", "zero_shot")]["full"], seg[("sam2_hiera_l", "encoder_ft")]["1"]
    assert rf.compare(ft1, zs) == "higher"
    assert says("SAM2 has the highest average at every number of labels")
    assert says("One labelled image per defect class already lifts SAM2 far above its untrained result")


def test_mae_against_imagenet():
    seg = rf.seg_stats("iou_macro")
    words = {s: rf.compare(seg[("mae_carinthia", "full_ft")][s], seg[("imagenet_vitb16", "full_ft")][s]) for s in rf.SHOTS}
    assert sorted(words.values()) == ["comparable"] * 3 + ["lower"] and words["4"] == "lower"
    assert says("The two starting points are comparable at three of the four amounts of labels. At four images per class the "
                "MAE start is lower.")
    assert says("Pre-training on SEM images did not help. I gave one model a head start on the SEM images alone, without "
                "labels. It never scored higher than the same model design with a head start on everyday photos. Across "
                "four amounts of labels: about the same three times, lower once.")
    assert says("help?](docs/04_q2_in_domain_pretraining.md) No.")
    assert says("The SEM head start never scored higher. Three times the two were about the same, and once it was lower.")


def test_false_alarms():
    fpr = rf.seg_stats("fpr_clean")
    assert fpr[("sam2_hiera_l", "zero_shot")]["full"].mean == 1.0
    nonzero = {a for a, d in fpr.items() if "full" in d and d["full"].mean > 0 and a != ("sam2_hiera_l", "zero_shot")}
    assert nonzero == {("dinov3_vitb16", "linear_head"), ("clip_vitb16", "linear_head")}
    assert says("With all labels, the rate is zero for every setup except the DINOv3 and CLIP linear heads")
    with open(RAW / "segmentation.csv", newline="", encoding="utf-8") as f:
        rep = {(r["backbone"], r["adapt"], r["shot"], int(r["seed"])): round(float(r["fpr_clean"]) * float(r["n_clean"]))
               for r in csv.DictReader(f) if int(r["seed"]) in rf.MAIN_SEEDS and not r.get("variant", "")
               and r.get("fpr_clean", "") != "" and r["shot"] in ("1", "4")}
    per = lambda b, a, s: sorted(rep[(b, a, s, sd)] for sd in sorted(rf.MAIN_SEEDS))   # noqa: E731
    for arm in (("sam2_hiera_l", "encoder_ft"), ("sam2_hiera_l", "lora"), ("imagenet_vitb16", "full_ft"),
                ("mae_carinthia", "full_ft")):
        lo0, lo1, hi = per(*arm, "1")
        assert lo0 <= 1 and lo1 <= 1 and hi >= 44, arm          # none or one in two repeats, almost all in the third
    assert says("SAM2 raised a false alarm on almost every defect-free image in one of the three repeats, and on none "
                "or one in the other two")
    assert says("ViT (ImageNet) and MAE (Carinthia) with full fine-tuning behave the same way")
    assert per("dinov2_vitb14", "lora", "1") == [0, 0, 0] and says("DINOv2 with LoRA raised none in any repeat")
    assert max(per("sam2_hiera_l", "encoder_ft", "4") + per("sam2_hiera_l", "lora", "4")) <= 1
    assert says("From four images per class SAM2 is at or near zero")
    spread = lb.false_alarm_spread("1")
    assert spread == (("sam2_hiera_l", "encoder_ft"), [0, 44, 0], 45)
    assert says("At 1 image per class some ± values are wider than the whole 0–1 range, because the 3 repeats disagree "
                "(for example SAM2 with encoder fine-tuning: 0, 44 and 0 of 45 images).")
    with open(RAW / "segmentation.csv", newline="", encoding="utf-8") as f:
        n = {r["n_clean"] for r in csv.DictReader(f) if int(r["seed"]) in rf.MAIN_SEEDS and not r.get("variant", "")
             and r.get("n_clean", "") != ""}
    assert n == {"45"} and says("(45 in each repeat)")


def test_noise_tradeoff():
    """Question 4: 'comparable' follows the interval over the 3 repeats (Student t), like every other question."""
    ms, nz = rf.min_snr_stats(), rf.noise_stats()
    d3h, d2h, d3l = ("dinov3_vitb16", "linear_head"), ("dinov2_vitb14", "linear_head"), ("dinov3_vitb16", "lora")
    tolerant, accurate = lb.noise_groups()
    assert tolerant == [d3h, d2h, d3l]
    assert [a for a in tolerant if a in accurate] == [d3l]
    rep = lb.min_snr_repeats()
    assert all(len(v) == 3 for v in rep.values())
    assert says("Three setups are comparable at tolerating the most noise: the DINOv3 and DINOv2 linear heads, and "
                "DINOv3 with LoRA.")
    assert says("On clean images the two linear heads are less accurate than the best setup. DINOv3 with LoRA is the "
                "exception. It is in the best group on both counts.")
    assert says("The setups that cope best with noise are mostly not the most accurate ones. Three setups tolerate the "
                "most noise. On clean images, the DINOv3 linear head and the DINOv2 linear head are less accurate than "
                "the best. DINOv3 with LoRA is the exception: it is in the best group on both counts.")
    assert says("The setups that tolerate the most noise are mostly not the most accurate ones.")
    assert says("Comparable at tolerating the most noise. Of these, only DINOv3 with LoRA is also comparable to the best "
                "on clean images.")
    assert says("3 setups are comparable at tolerating the most noise. Of these, DINOv3 with LoRA is also comparable to "
                "the best on clean images.")
    assert ("resnet50", "full_ft") not in ms                         # never reaches 90 % of its clean Dice on the grid
    clean = {a: v[0][2] for a, v in nz.items()}
    assert ("resnet50", "full_ft") in tied_with_best(clean)
    most_accurate = max(clean, key=lambda a: clean[a].mean)
    assert most_accurate not in tolerant
    res = rep[("resnet50", "full_ft")]
    others = max(sum(v) / len(v) for a, v in rep.items() if a != ("resnet50", "full_ft"))
    assert sum(math.isinf(v) for v in res) == 1 and min(res) > others
    assert says("The setup with the highest average Dice on clean images is not among the most noise-tolerant ones.")
    assert sorted(f"{v:.3f}" for v in res if math.isfinite(v)) == ["0.933", "0.943"]
    assert says("ResNet-50 is comparable to the best on clean images. Under noise, in one of the three repeats it was "
                "already below the 90 % mark at the mildest level I tested; in the other two its value was 0.933 and "
                "0.943.")
    lams = {lam for v in nz.values() for lam, _, _ in v if math.isfinite(lam)}
    assert len(lams) == 8 and says("Poisson noise (eight levels, set by λ, the number of electrons per pixel; a smaller "
                                   "λ means more noise) and reduced contrast (five levels)")
    with open(RAW / "noise_grid.csv", newline="", encoding="utf-8") as f:
        assert len({r["contrast"] for r in csv.DictReader(f)}) == 5
    assert says("in one of the three repeats its Dice is already below 90 % of its clean value at the mildest noise "
                "level tested")
    for arm, (x, lo, hi) in ms.items():                          # the chart draws the same interval as Table 2
        m = rf.mean_ci95(rep[arm])
        assert abs(x - m.mean) < 1e-9 and abs(hi - lo - 2 * m.ci95) < 1e-9
    assert says("Both bars are 95% confidence intervals over the 3 repeats, the same as in Table 2")


def test_openworld():
    ow = rf.openworld_stats()
    bal = {b: m for (b, s), m in ow.items() if s == "balanced"}
    general = {"imagenet_vitb16", "dinov2_vitb14", "dinov3_vitb16", "clip_vitb16"}
    assert tied_with_best(bal) == general
    assert all(rf.compare(bal["mae_carinthia"], bal[b]) == "lower" for b in general)
    assert all(rf.compare(bal[b], bal["row_mean_intensity"]) == "higher" for b in general)
    assert all(ow[(b, "all")].mean < bal[b].mean for b in bal)
    assert says("the four general-purpose models are comparable, and each is higher than the row-mean brightness "
                "reference")
    assert says("all of them score higher than the row-mean brightness reference")
    assert says("The MAE that has only seen SEM images is lower than all four")
    assert says("On all images every score drops sharply")


def test_miic():
    mi = rf.miic_stats()
    sam, dino = mi[("sam2_hiera_l", "knn_frozen")], mi[("dinov2_vitb14", "knn_frozen")]
    assert rf.compare(sam, dino) == "comparable" and rf.compare(sam, mi[("dinov2_vitb14", "knn_frozen_tok64")]) == "comparable"
    assert sam.mean > 0.95 and dino.mean > 0.95 and says("the best models reach an image AUROC above 0.95")
    assert says("SAM2 and DINOv2 are comparable at spotting abnormal images")
    for (b, ad), m in mi.items():
        if ad == "knn_frozen_tok64":
            assert rf.compare(m, mi[(b, "knn_frozen")]) != "higher", b
    assert says("SAM2 and DINOv2 are comparable at both grid sizes. The denser grid helps no ViT-B model")


def test_dataset_counts():
    with open(REPO / "data" / "index_carinthia_s.csv", newline="", encoding="utf-8") as f:
        cls = [r["cls"] for r in csv.DictReader(f)]
    assert len(cls) == 4591 and says("holds 4,591 SEM images")      # one of them is excluded from every split
    with open(REPO / "data" / "annotation_anomalies.csv", newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 1 and says("4,590")
    assert round(100 * cls.count("3") / len(cls)) == 87 and says("Class 3 holds 87 % of the images")
    assert cls.count("2") == 8 and cls.count("5") == 4 and says("classes 2 and 5 have only 8 and 4 images")
    assert len(lb.REFS) == 24


def test_one_image_is_not_yet_reliable():
    """Home page (generated) and question 1 page: SAM2's false alarms at 1 image per class, repeat by repeat."""
    enc, lora, dino = ("sam2_hiera_l", "encoder_ft"), ("sam2_hiera_l", "lora"), ("dinov2_vitb14", "lora")
    assert rf.unstable_at_one(enc) and rf.unstable_at_one(lora)
    assert len(rf.false_alarm_counts(enc, "1")) == 3 and rf.worst_from_four(enc) == 0 and rf.worst_from_four(lora) <= 1
    assert says("One image is not yet reliable, though. In one of my three repeats it raised a false alarm on almost every "
                "defect-free image. From four images per class on, that problem was gone.")
    assert says("Label at least four per class, try SAM2, and add more only if it is not enough.")
    seg = rf.seg_stats("iou_macro")
    best = max((a for a in seg if "1" in seg[a]), key=lambda a: seg[a]["1"].mean)
    assert best == lora and rf.compare(seg[dino]["1"], seg[best]["1"]) == "comparable"
    assert all(k == 0 for k, _ in rf.false_alarm_counts(dino, "1"))
    dino3 = ("dinov3_vitb16", "lora")
    assert rf.compare(seg[dino3]["1"], seg[best]["1"]) == "comparable"
    assert all(k == 0 for k, _ in rf.false_alarm_counts(dino3, "1"))
    assert says("Not yet reliable: in one of three repeats it raised a false alarm on almost every defect-free image. "
                "DINOv3 with LoRA and DINOv2 with LoRA are comparable in IoU and raised no false alarm in any repeat.")
    assert says("One image per class is not yet reliable for SAM2. In one of the three repeats it raised a false alarm "
                "on almost every defect-free image, and on none or one in the other two.")
    assert says("DINOv2 with LoRA is comparable to SAM2 in IoU at one image per class, and it raised no false alarm in "
                "any repeat.")


def test_half_right():
    """Home page, 'What I expected': which half of 'the bigger the model, the smarter' held."""
    seg = rf.seg_stats("iou_macro")
    for s in ("1", "4", "10"):                                   # highest average, not better than all the others
        assert max((a for a in seg if s in seg[a]), key=lambda a: seg[a][s].mean)[0] == "sam2_hiera_l", s
    full = {a: d["full"] for a, d in seg.items() if "full" in d}
    best = max(full, key=lambda a: full[a].mean)
    assert best[0] == "sam2_hiera_l" and rf.compare(full[("resnet50", "full_ft")], full[best]) == "comparable"
    mi = rf.miic_stats()
    assert rf.compare(mi[("dinov2_vitb14", "knn_frozen")], mi[("sam2_hiera_l", "knn_frozen")]) == "comparable"
    with open(RAW / "segmentation.csv", newline="", encoding="utf-8") as f:
        size = {(r["backbone"], r["adapt"]): int(r["trainable_params"]) for r in csv.DictReader(f)
                if r["adapt"] in ("full_ft", "encoder_ft") and not r.get("variant", "")}
    sam = size[("sam2_hiera_l", "encoder_ft")]                   # trained weights: SAM2's encoder against whole models
    assert sam > size[("imagenet_vitb16", "full_ft")] > size[("resnet50", "full_ft")]
    assert says("The right half: with very few labels, SAM2, the biggest model, had the highest average score, though "
                "with one labelled image per class 9 other setups were comparable. The wrong half: with enough labels an "
                "older, smaller network caught up, and at spotting abnormal images the smaller DINOv2 was level with it.")


def test_split_counts_and_how_iou_is_computed():
    """docs/02 and docs/03: the split-A counts of each repeat, and IoU as eval.py computes and averages it."""
    import json
    from collections import Counter

    import numpy as np

    sys.path.insert(0, str(REPO))
    import eval as ev

    found = set()
    for s in range(3):                                           # the three repeats of every table
        d = json.loads((REPO / "data" / "splits" / f"A_seed{s}.json").read_text(encoding="utf-8"))
        test = Counter(x["cls"] for x in d["test"])
        found.add((len(d["train"]), len(d["val"]), len(d["test"]), test["1"], test["3"], test["4"]))
    assert len(found) == 1                                       # the same counts, different images
    (n_train, n_val, n_test, c1, c3, c4), = found
    with open(REPO / "data" / "annotation_anomalies.csv", newline="", encoding="utf-8") as f:
        left_out = [r["cls"] for r in csv.DictReader(f)]
    assert n_train + n_val + n_test == 4591 - len(left_out) == 4590 and left_out == ["6"]
    assert says(f"Each repeat has {n_train:,} training, {n_val} validation and {n_test} test images (4,590 in all: one "
                "defect-free image with a faulty outline is left out).")
    assert says(f"Those three classes hold {c1 + c3 + c4} of the {n_test} test images: {c1}, {c3} and {c4}.")
    with open(RAW / "segmentation.csv", newline="", encoding="utf-8") as f:   # the runs were scored on these
        runs = {(r["n_images"], r["n_cls1"], r["n_cls3"], r["n_cls4"]) for r in csv.DictReader(f)
                if r["backbone"] in ("mae_carinthia", "imagenet_vitb16")}
    assert runs == {(str(n_test), str(c1), str(c3), str(c4))}

    expert, model = np.array([[1, 1, 1, 0]], bool), np.array([[0, 1, 1, 1]], bool)   # both 2, either 4
    assert ev.iou(model, expert) == 0.5 == np.count_nonzero(model & expert) / np.count_nonzero(model | expert)
    recs = [{"cls": "1", "iou": 0.2}, {"cls": "1", "iou": 0.4}, {"cls": "3", "iou": 0.9}, {"cls": "4", "iou": 0.6},
            {"cls": "6", "iou": 1.0, "pred_area": 0}]
    agg = ev.aggregate_by_class(recs, metrics=("iou",), macro_classes=ev.MAIN_MACRO_CLASSES,
                                clean_classes=ev.CLEAN_CLASSES)
    assert agg["per_class"]["1"]["iou"] == pytest.approx(0.3)                # per image, then per class,
    assert agg["macro"]["iou"] == pytest.approx((0.3 + 0.9 + 0.6) / 3)      # then over classes 1, 3 and 4
    assert ev.MAIN_MACRO_CLASSES == ("1", "3", "4")
    assert "macro_classes=ev.MAIN_MACRO_CLASSES" in (REPO / "train.py").read_text(encoding="utf-8")
    assert says("IoU, short for intersection over union, is the area that both the model and the expert marked, divided "
                "by the area that either of them marked; it is computed for each test image and averaged over the test "
                "images of each defect class, then over the classes (see macro).")
    assert says("For each test image it is the area that both the model and the expert marked, divided by the area that "
                "either of them marked: 1 is a perfect match, 0 means no overlap. I average it over the test images of "
                "each defect class, then over classes 1, 3 and 4, because classes 2 and 5 have too few images.")


def test_both_question_2_models_were_trained_the_same_way():
    """docs/04: ViT (ImageNet) and MAE (Carinthia) had the same fine-tuning settings at every amount of labels."""
    import json

    import yaml

    cfg = yaml.safe_load((REPO / "configs" / "config.yaml").read_text(encoding="utf-8"))
    ft = yaml.safe_load((REPO / "configs" / "adapt" / "full_ft.yaml").read_text(encoding="utf-8"))
    for b in ("mae_carinthia", "imagenet_vitb16"):              # no backbone overrides a training setting
        own = yaml.safe_load((REPO / "configs" / "backbone" / f"{b}.yaml").read_text(encoding="utf-8"))
        assert set(own) == {"name", "pad_multiple"}, own
    with open(RAW / "segmentation.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["adapt"] == "full_ft" and not r.get("variant", "")
                and r["backbone"] in ("mae_carinthia", "imagenet_vitb16")]
    run = {}
    for r in rows:
        p = dict(kv.split("=", 1) for kv in r["params"].split(";"))
        run[(r["backbone"], r["shot"], r["seed"])] = (float(p["lr"]), int(p["bs"]), int(p["epochs"]), int(p["steps"]))
    assert len(run) == 24
    for (b, shot, seed), v in run.items():
        assert run[("mae_carinthia", shot, seed)] == run[("imagenet_vitb16", shot, seed)] == v
    kshot = json.loads((REPO / "data" / "splits" / "kshot_A_seed0.json").read_text(encoding="utf-8"))
    one = sum(len(v) for v in kshot["shots"]["1"]["0"].values())             # one image for each of the classes
    assert one == 6
    lr = {v[0] for v in run.values()}
    assert lr == {ft["lr"]} == {0.0001}
    assert {v[1] for (_, s, _), v in run.items() if s != "1"} == {cfg["batch_size"]} == {8}
    assert {v[1] for (_, s, _), v in run.items() if s == "1"} == {one}
    assert {(v[2], v[3] >= cfg["min_steps"]) for (_, s, _), v in run.items() if s == "full"} == {(ft["epochs"], True)}
    assert min(v[3] for (_, s, _), v in run.items() if s != "full") >= cfg["min_steps"] == 400
    assert says(f"They were also trained the same way: learning rate {ft['lr']:g}, {cfg['batch_size']} images per "
                f"training step (all {one} at one image per class), {ft['epochs']} passes over the training images with "
                f"all labels and at least {cfg['min_steps']} steps with fewer.")
