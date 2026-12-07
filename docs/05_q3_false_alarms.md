[Home](../README.md) · [← 4 · Q2 · Pre-training on SEM images](04_q2_in_domain_pretraining.md) · [6 · Q4 · Image noise →](06_q4_image_noise.md)

# 5 · Question 3: Do the models raise false alarms on defect-free images?

Untrained SAM2 does, on every one. With all labels almost every setup raises none. With one labelled image per class
the three repeats disagree sharply.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/failures_dark.png">
  <img alt="Two failure modes on defect-free images: SAM2 fine-tuned on one image per class marks a thin stripe along the image border, and the CLIP linear head raises a false alarm at the right image edge; each with an enlarged crop." src="readme/failures_light.png" width="100%">
</picture>
<sub>Defect-free test images, so every orange pixel is a false alarm. SAM2 fine-tuned on one image per class marks a thin stripe along the image border. The CLIP linear head raises a false alarm at the right edge. Each is shown with an enlarged crop. Images: Carinthia-S, Kofler &amp; Hasić, CC BY 4.0.</sub>

## How I tested it

In production, most inspected sites have no defect. A model that marks something on every clean image is of no use,
however well it outlines real defects.

Every test set holds defect-free images (45 in each repeat). I counted the share of them on which a model marks at
least one pixel as a defect. This share is the false-alarm rate, and lower is better. The code calls it `fpr_clean`.

Where the rate was not zero, I looked for the cause. I drew a heat map of what the model reacts to (Grad-CAM). I also
replaced the image border with a mirrored copy of the interior, or cropped the edge off, and ran the model again.

## Numbers

<!-- TABLES:BEGIN -->
_Full tables, per-class columns and supplementary tables: [results/tables.md](../results/tables.md)._

How to read these tables (± values, ★, ↓): [models and terms](02_models_and_terms.md#how-to-read-the-tables).

### Table 1 (excerpt). False alarms on defect-free images

**False-alarm rate at each number of labelled images per class** (lower is better)

| setup | 1 image per class ↓ | 4 ↓ | 10 ↓ | all labels ↓ |
|---|---|---|---|---|
| Sauvola (classical, no training) | – | – | – | ★ 0.000 ± 0.000 |
| ResNet-50 + UPerNet, full fine-tuning | – | – | – | ★ 0.000 ± 0.000 |
| SAM2, zero-shot | – | – | – | 1.000 ± 0.000 |
| SAM2, encoder fine-tuning | ★ 0.326 ± 1.402 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 |
| SAM2, LoRA | ★ 0.333 ± 1.387 | ★ 0.007 ± 0.032 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 |
| ViT (ImageNet), linear head | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 |
| ViT (ImageNet), LoRA | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 |
| ViT (ImageNet), full fine-tuning | ★ 0.333 ± 1.387 | ★ 0.015 ± 0.032 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 |
| DINOv2, linear head | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 |
| DINOv2, LoRA | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 |
| DINOv3, linear head | ★ 0.015 ± 0.064 | ★ 0.007 ± 0.032 | ★ 0.007 ± 0.032 | ★ 0.015 ± 0.032 |
| DINOv3, LoRA | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 | ★ 0.000 ± 0.000 |
| CLIP, linear head | 0.785 ± 0.590 | 0.852 ± 0.422 | 0.911 ± 0.253 | 0.119 ± 0.115 |
| MAE (Carinthia), full fine-tuning | ★ 0.341 ± 1.419 | ★ 0.015 ± 0.032 | ★ 0.015 ± 0.032 | ★ 0.000 ± 0.000 |

**IoU at 1 labelled image per class and with all labels**

| setup | IoU, 1 image per class | IoU, all labels |
|---|---|---|
| Sauvola (classical, no training) | – | 0.415 ± 0.020 |
| ResNet-50 + UPerNet, full fine-tuning | – | ★ 0.867 ± 0.025 |
| SAM2, zero-shot | – | 0.471 ± 0.072 |
| SAM2, encoder fine-tuning | ★ 0.818 ± 0.032 | ★ 0.888 ± 0.025 |
| SAM2, LoRA | ★ 0.819 ± 0.064 | ★ 0.884 ± 0.028 |
| ViT (ImageNet), linear head | ★ 0.604 ± 0.182 | 0.757 ± 0.023 |
| ViT (ImageNet), LoRA | 0.669 ± 0.045 | ★ 0.852 ± 0.019 |
| ViT (ImageNet), full fine-tuning | ★ 0.746 ± 0.109 | ★ 0.869 ± 0.023 |
| DINOv2, linear head | ★ 0.696 ± 0.138 | 0.782 ± 0.069 |
| DINOv2, LoRA | ★ 0.746 ± 0.157 | ★ 0.872 ± 0.009 |
| DINOv3, linear head | ★ 0.692 ± 0.175 | 0.785 ± 0.046 |
| DINOv3, LoRA | ★ 0.775 ± 0.032 | 0.854 ± 0.003 |
| CLIP, linear head | ★ 0.595 ± 0.181 | 0.721 ± 0.021 |
| MAE (Carinthia), full fine-tuning | ★ 0.676 ± 0.094 | ★ 0.854 ± 0.010 |

- IoU is averaged over defect classes 1, 3 and 4 on the test images of split A.
- "–" means the setup was not run at that amount of labels. Sauvola and SAM2 zero-shot use no training labels, so their single result is under all labels. ResNet-50 + UPerNet was trained with all labels only.
- With 1, 4 and 10 images the model is scored as it is at the end of training. With all labels it is scored at the training step that did best on the validation images (images kept apart from training and from the test, used only to pick that step).
- A false alarm is a defect-free (class 6) test image on which the model marks at least one pixel.
- All columns, Dice included: Table 1 on the [question 1 page](03_q1_labelled_images.md#table-1-outlining-defects-from-few-labelled-images).

At 1 image per class some ± values are wider than the whole 0–1 range, because the 3 repeats disagree (for example SAM2 with encoder fine-tuning: 0, 44 and 0 of 45 images). The per-repeat table below shows the counts.

#### False alarms in each repeat at 1 labelled image per class

Defect-free test images with a false alarm, out of the defect-free test images of that repeat. The averages above hide that the repeats disagree.

| setup | repeat 1 | repeat 2 | repeat 3 |
|---|---|---|---|
| SAM2, encoder fine-tuning | 0 of 45 | 44 of 45 | 0 of 45 |
| SAM2, LoRA | 0 of 45 | 44 of 45 | 1 of 45 |
| ViT (ImageNet), full fine-tuning | 1 of 45 | 44 of 45 | 0 of 45 |
| MAE (Carinthia), full fine-tuning | 1 of 45 | 45 of 45 | 0 of 45 |
| DINOv2, LoRA | 0 of 45 | 0 of 45 | 0 of 45 |

<!-- TABLES:END -->

## What to watch for

With all labels, the rate is zero for every setup except the DINOv3 and CLIP linear heads.

With one image per class the repeats disagree. SAM2 raised a false alarm on almost every defect-free image in one of
the three repeats, and on none or one in the other two. ViT (ImageNet) and MAE (Carinthia) with full fine-tuning
behave the same way. DINOv2 with LoRA raised none in any repeat. From four images per class SAM2 is at or near zero.

IoU does not show any of this, because it is computed on images with defects only.

For SAM2 trained on one image per class, the false alarms are thin stripes on the image border. In this dataset the
defect-free images have darker rows at the edge than the other classes. When I replaced the border band with a
mirrored copy of the interior, the SAM2 stripes disappeared completely.

CLIP's false alarms are a different case. They sit at the right edge of the image. Cropping that edge off the input
did not remove them, so I cannot put them down to the dark border rows.

The details of both checks are in [data/DATASET.md](../data/DATASET.md) and [results/tables.md](../results/tables.md).

So on these data, defect-free images have to be reported separately. That is why the false-alarm rate sits next to
[IoU](02_models_and_terms.md#terms) in every table.

---

[Home](../README.md) · [← 4 · Q2 · Pre-training on SEM images](04_q2_in_domain_pretraining.md) · [6 · Q4 · Image noise →](06_q4_image_noise.md)
