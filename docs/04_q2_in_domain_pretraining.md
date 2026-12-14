[Home](../README.md) · [← 3 · Q1 · Labelled images](03_q1_labelled_images.md) · [5 · Q3 · False alarms →](05_q3_false_alarms.md)

# 4 · Question 2: Does pre-training on the SEM images themselves help?

No. I gave one model a head start by letting it study the SEM images on its own, without labels. I gave a copy of
the same model a head start on everyday photos instead. Then I trained both on the same labelled SEM images, four
times, each time with more labels. The SEM head start never scored higher. Three times the two were about the same,
and once it was lower.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/pretrain_dark.png">
  <img alt="Three test images (defect classes 1, 3 and 4) outlined by the same model design, ViT-B/16, after full fine-tuning on four labelled images per class. Top row: started from ViT (ImageNet). Bottom row: started from MAE (Carinthia). Both follow the expert outline on classes 3 and 4 and both break up the long class-1 defect; the MAE (Carinthia) row has the lower IoU on the class-1 and class-3 images." src="readme/pretrain_light.png" width="100%">
</picture>
<sub>Top row: start from ImageNet. Bottom row: start from MAE (Carinthia), a masked autoencoder that taught itself on the SEM images by filling in hidden parts of them. Both after training on four labelled images per class. Orange: what the model marked. Green outline: what the expert marked. The row titles give the average ± 95% confidence interval over the 3 repeats. Three images only illustrate the comparison; the conclusion rests on the numbers below. Images: Carinthia-S, Kofler &amp; Hasić, CC BY 4.0.</sub>

## How I tested it

SEM images look nothing like the photographs most models learn from. The usual advice is to pre-train a model on your
own kind of images first.

I followed that advice with a masked autoencoder (MAE). It hides three quarters of each image and learns to fill them
in, so it needs no labels. I pre-trained it on the SEM training images of this benchmark alone, once for each
repeat.

Then I fitted the same model twice by full fine-tuning. One copy started from this MAE. The other started from weights
learned on everyday photos (ImageNet). Both got the same labelled images, at every amount of labels. They were also
trained the same way: learning rate 0.0001, 8 images per training step (all 6 at one image per class), 20 passes over
the training images with all labels and at least 400 steps with fewer.

The figure shows both after training on four labelled images per class. Both curves are also in the right panel of
the figure on the [question 1 page](03_q1_labelled_images.md), as the blue and green dotted lines.

## Numbers

<!-- TABLES:BEGIN -->
_Full tables, per-class columns and supplementary tables: [results/tables.md](../results/tables.md)._

How to read these tables (± values, ★, ↓): [models and terms](02_models_and_terms.md#how-to-read-the-tables).

### Table 1 (excerpt). ViT (ImageNet) against MAE (Carinthia), both with full fine-tuning

| labelled images per class | IoU, ViT (ImageNet) | IoU, MAE (Carinthia) | MAE (Carinthia) compared with ViT (ImageNet) |
|---|---|---|---|
| 1 | 0.746 ± 0.109 | 0.676 ± 0.094 | comparable |
| 4 | 0.816 ± 0.014 | 0.751 ± 0.032 | lower |
| 10 | 0.835 ± 0.033 | 0.786 ± 0.053 | comparable |
| all | 0.869 ± 0.023 | 0.854 ± 0.010 | comparable |

Same runs as Table 1 on the [question 1 page](03_q1_labelled_images.md#table-1-outlining-defects-from-few-labelled-images). "higher" / "lower" only where the 95% intervals do not overlap.

<!-- TABLES:END -->

## What to watch for

The two starting points are comparable at three of the four amounts of labels. At four images per class the MAE start
is lower.

At this dataset size, a few thousand SEM images did not replace pre-training on a very large set of everyday photos.
I did not test a larger set of SEM images.

The same MAE also groups defect types less well than the general-purpose models
([question 5](07_q5_grouping_without_labels.md)).

The pre-training recipe and the released weights are described on the
[data and licences page](11_data_and_licences.md#released-weights-mae-carinthia).

---

[Home](../README.md) · [← 3 · Q1 · Labelled images](03_q1_labelled_images.md) · [5 · Q3 · False alarms →](05_q3_false_alarms.md)
