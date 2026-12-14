[Home](../README.md) · [← 2 · Models and terms](02_models_and_terms.md) · [4 · Q2 · Pre-training on SEM images →](04_q2_in_domain_pretraining.md)

# 3 · Question 1: How many labelled images does each model need?

One labelled image per defect class already lifts SAM2 far above its untrained result. More labels still help, and
with all of them several other models catch up.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/shot_curve_dark.png">
  <img alt="IoU against the number of labelled images per class. Left: models kept fixed, with a linear head; DINOv2 and DINOv3 have the highest averages. Right: fine-tuned setups; SAM2 with encoder fine-tuning and SAM2 with LoRA have the highest averages from one image per class. A dotted line marks SAM2 with no training at 0.47." src="readme/shot_curve_light.png" width="100%">
</picture>
<sub>Average IoU over defect classes 1, 3 and 4 on the test images. Line: average of the 3 repeats. Band: 95% confidence interval. Left: models kept fixed, with a linear head. Right: fine-tuned models. The dotted line marks SAM2 with no training. Line style shows the way of fitting the model.</sub>

## How I tested it

I trained every model setup with 1, 4 or 10 labelled images per defect class, and once with all of them. An expert
had drawn the outline of every defect in these images. Each run was repeated three times. Every repeat divides the
images differently into training, validation and test images, and all setups share the same divisions. Each repeat
has 3,211 training, 460 validation and 919 test images (4,590 in all: one defect-free image with a faulty outline is
left out).

The score is [IoU](02_models_and_terms.md#terms). For each test image it is the area that both the model and the expert
marked, divided by the area that either of them marked: 1 is a perfect match, 0 means no overlap. I average it over the
test images of each defect class, then over classes 1, 3 and 4, because classes 2 and 5 have too few images. Those
three classes hold 871 of the 919 test images: 11, 802 and 58.

Training SAM2 was the slow part. I have one RTX 4090 (24 GB), and it only fits one or two images at a time. With all
labels, one SAM2 training run took about 2.4 GPU-hours. A DINOv2 run with LoRA took about 0.3 GPU-hours. The home
page compares runs with four labelled images per class instead: there a DINOv2 run with LoRA took about 30 % of the
GPU time of a SAM2 run.

The animation shows SAM2 on three test images. Its orange outline moves onto the expert's green one as I add labelled
images.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/anim_shots_dark.gif">
  <img alt="Animation: SAM2 with encoder fine-tuning after 0, 1, 4, 10 and all labelled images per class, on the three example test images of the home page; the predictions move onto the expert outline as labels are added, and the bars of average IoU fill in." src="readme/anim_shots_light.gif" width="100%">
</picture>
<sub>The same three test images as on the home page. Bars: average ± 95% confidence interval over the 3 repeats. Images: Carinthia-S, Kofler &amp; Hasić, CC BY 4.0.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/anim_shot_curve_dark.gif">
  <img alt="Animation: the IoU of the fine-tuned setups against the number of labelled images per class, drawn one step at a time (1, 4, 10, all)." src="readme/anim_shot_curve_light.gif" width="100%">
</picture>

## Numbers

<!-- TABLES:BEGIN -->
_Full tables, per-class columns and supplementary tables: [results/tables.md](../results/tables.md)._

How to read these tables (± values, ★, ↓): [models and terms](02_models_and_terms.md#how-to-read-the-tables).

### Table 1. Outlining defects from few labelled images

Carinthia-S, split A, 14 setups, 3 repeats.

**Table 1a. IoU at each number of labelled images per class**

| setup | 1 image per class | 4 | 10 | all labels |
|---|---|---|---|---|
| Sauvola (classical, no training) | – | – | – | 0.415 ± 0.020 |
| ResNet-50 + UPerNet, full fine-tuning | – | – | – | ★ 0.867 ± 0.025 |
| SAM2, zero-shot | – | – | – | 0.471 ± 0.072 |
| SAM2, encoder fine-tuning | ★ 0.818 ± 0.032 | ★ 0.855 ± 0.033 | ★ 0.871 ± 0.018 | ★ 0.888 ± 0.025 |
| SAM2, LoRA | ★ 0.819 ± 0.064 | ★ 0.867 ± 0.032 | ★ 0.870 ± 0.034 | ★ 0.884 ± 0.028 |
| ViT (ImageNet), linear head | ★ 0.604 ± 0.182 | 0.694 ± 0.044 | 0.735 ± 0.024 | 0.757 ± 0.023 |
| ViT (ImageNet), LoRA | 0.669 ± 0.045 | 0.764 ± 0.038 | 0.784 ± 0.035 | ★ 0.852 ± 0.019 |
| ViT (ImageNet), full fine-tuning | ★ 0.746 ± 0.109 | 0.816 ± 0.014 | ★ 0.835 ± 0.033 | ★ 0.869 ± 0.023 |
| DINOv2, linear head | ★ 0.696 ± 0.138 | 0.755 ± 0.024 | 0.770 ± 0.023 | 0.782 ± 0.069 |
| DINOv2, LoRA | ★ 0.746 ± 0.157 | ★ 0.814 ± 0.050 | 0.823 ± 0.007 | ★ 0.872 ± 0.009 |
| DINOv3, linear head | ★ 0.692 ± 0.175 | 0.754 ± 0.038 | 0.760 ± 0.038 | 0.785 ± 0.046 |
| DINOv3, LoRA | ★ 0.775 ± 0.032 | 0.797 ± 0.018 | 0.802 ± 0.024 | 0.854 ± 0.003 |
| CLIP, linear head | ★ 0.595 ± 0.181 | 0.669 ± 0.042 | 0.686 ± 0.008 | 0.721 ± 0.021 |
| MAE (Carinthia), full fine-tuning | ★ 0.676 ± 0.094 | 0.751 ± 0.032 | 0.786 ± 0.053 | ★ 0.854 ± 0.010 |

**Table 1b. With all labels**

| setup | IoU | Dice | false alarms ↓ |
|---|---|---|---|
| Sauvola (classical, no training) | 0.415 ± 0.020 | 0.543 ± 0.020 | ★ 0.000 ± 0.000 |
| ResNet-50 + UPerNet, full fine-tuning | ★ 0.867 ± 0.025 | ★ 0.916 ± 0.020 | ★ 0.000 ± 0.000 |
| SAM2, zero-shot | 0.471 ± 0.072 | 0.552 ± 0.088 | 1.000 ± 0.000 |
| SAM2, encoder fine-tuning | ★ 0.888 ± 0.025 | ★ 0.930 ± 0.017 | ★ 0.000 ± 0.000 |
| SAM2, LoRA | ★ 0.884 ± 0.028 | ★ 0.927 ± 0.026 | ★ 0.000 ± 0.000 |
| ViT (ImageNet), linear head | 0.757 ± 0.023 | 0.844 ± 0.021 | ★ 0.000 ± 0.000 |
| ViT (ImageNet), LoRA | ★ 0.852 ± 0.019 | ★ 0.905 ± 0.012 | ★ 0.000 ± 0.000 |
| ViT (ImageNet), full fine-tuning | ★ 0.869 ± 0.023 | ★ 0.914 ± 0.018 | ★ 0.000 ± 0.000 |
| DINOv2, linear head | 0.782 ± 0.069 | 0.860 ± 0.052 | ★ 0.000 ± 0.000 |
| DINOv2, LoRA | ★ 0.872 ± 0.009 | ★ 0.920 ± 0.007 | ★ 0.000 ± 0.000 |
| DINOv3, linear head | 0.785 ± 0.046 | 0.855 ± 0.041 | ★ 0.015 ± 0.032 |
| DINOv3, LoRA | 0.854 ± 0.003 | ★ 0.908 ± 0.007 | ★ 0.000 ± 0.000 |
| CLIP, linear head | 0.721 ± 0.021 | 0.816 ± 0.014 | 0.119 ± 0.115 |
| MAE (Carinthia), full fine-tuning | ★ 0.854 ± 0.010 | ★ 0.906 ± 0.008 | ★ 0.000 ± 0.000 |

- IoU and Dice are averaged over defect classes 1, 3 and 4 on the test images of split A.
- "–" means the setup was not run at that amount of labels. Sauvola and SAM2 zero-shot use no training labels, so their single result is under all labels. ResNet-50 + UPerNet was trained with all labels only.
- With 1, 4 and 10 images the model is scored as it is at the end of training. With all labels it is scored at the training step that did best on the validation images (images kept apart from training and from the test, used only to pick that step).
- A false alarm is a defect-free (class 6) test image on which the model marks at least one pixel.
- CLIP's false alarms at 1, 4 and 10 images sit at the right edge of the image ([results/tables.md](../results/tables.md)).

<!-- TABLES:END -->

## What to watch for

SAM2 has the highest average at every number of labels. With one image per class the intervals are wide, though.
9 other setups are comparable to it there, 8 of them from other models.

With one image per class, SAM2 with encoder fine-tuning scores 0.82. With all labels it scores 0.89, which is higher.
For SAM2 with LoRA the same two scores are 0.82 and 0.88, and their intervals overlap. Whether that gain from one
image per class to all labels is worth the labelling is your call.

One image per class is not yet reliable for SAM2. In one of the three repeats it raised a false alarm on almost
every defect-free image, and on none or one in the other two. From four images per class it is at or near zero.
IoU does not show this, because it is computed on images with defects only. The counts for each repeat are on the
[question 3 page](05_q3_false_alarms.md#numbers).

DINOv2 with LoRA is comparable to SAM2 in IoU at one image per class, and it raised no false alarm in any repeat.

With all labels, seven setups are comparable. One of them is ResNet-50, an older network that is not a foundation
model.

No setup with a linear head is comparable to the best once all labels are used. Keeping the model fixed and training
only a small layer on top is not enough here.

---

[Home](../README.md) · [← 2 · Models and terms](02_models_and_terms.md) · [4 · Q2 · Pre-training on SEM images →](04_q2_in_domain_pretraining.md)
