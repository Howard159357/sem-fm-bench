[Home](../README.md) · [← 6 · Q4 · Image noise](06_q4_image_noise.md) · [8 · Q6 · Another dataset →](08_q6_other_dataset.md)

# 7 · Question 5: Can the models group defects without any label?

Yes for known defect types, on a balanced set of images and with the number of types given. There the four
general-purpose models are comparable, and all of them score higher than the row-mean brightness reference.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/openworld_dark.png">
  <img alt="Grouping score (NMI) of each model, used with no training, on all images and on a class-balanced subset. On the balanced subset ViT (ImageNet), DINOv2, CLIP and DINOv3 are between 0.72 and 0.76 and comparable; MAE (Carinthia) is lower at 0.54 and the row-mean brightness reference lowest at 0.39. On all images every value is much lower." src="readme/openworld_light.png" width="100%">
</picture>
<sub>Hollow marker: all 4,590 images. Filled marker: the balanced subset, with at most 100 images per class. Bar: 95% interval of the balanced value. It only shows how much the score changes when k-means, the grouping method, starts from a different random point.</sub>

## How I tested it

A new defect type shows up before anyone has labelled it. If a model already tells defect types apart, new ones can be
found by sorting the images into groups.

Each model is used with no training. It turns an image into one list of numbers. A standard grouping method, k-means,
sorts these lists into as many groups as there are true classes. [NMI](02_models_and_terms.md#terms) then scores how well the groups match
the classes, and 1 is perfect.

Most images belong to one class. So I report the score twice: on all images, and on a balanced subset with at most
100 images per class. Classes 2 and 5 have fewer than 100 images, so they keep all of theirs. The groups are closer
in size, but not equal.

As a lower reference I use row-mean brightness: the average brightness of each image row, which needs no model. A model has to beat it to
show that it sees more than brightness.

This tests whether known defect types separate. I also ran it with one class left out of the images. Those runs are
in [results/tables.md](../results/tables.md), with ARI (a second score of how well the groups match the classes, up to
1) and the error in the estimated number of classes.

## Numbers

<!-- TABLES:BEGIN -->
_Full tables, per-class columns and supplementary tables: [results/tables.md](../results/tables.md)._

How to read these tables (± values, ★, ↓): [models and terms](02_models_and_terms.md#how-to-read-the-tables).

### Table 3. Grouping without labels

Split B, k-means with the true number of classes, no training.

| model (no training) | NMI, all 4,590 images | NMI, balanced subset (≤ 100 per class) |
|---|---|---|
| ViT (ImageNet) | ★ 0.473 ± 0.001 | ★ 0.760 ± 0.033 |
| DINOv2 | 0.389 ± 0.001 | ★ 0.757 ± 0.029 |
| DINOv3 | 0.390 ± 0.000 | ★ 0.716 ± 0.021 |
| CLIP | 0.383 ± 0.001 | ★ 0.746 ± 0.067 |
| MAE (Carinthia) | 0.337 ± 0.000 | 0.543 ± 0.034 |
| row-mean brightness (no model) | 0.125 ± 0.000 | 0.391 ± 0.044 |

The intervals reflect the random start of k-means only. Row-mean brightness is the lower reference. SAM2 was not run in this experiment. 4,590 = the 4,591 Carinthia images minus one class-6 image with an inconsistent mask, excluded from every split ([data/annotation_anomalies.csv](../data/annotation_anomalies.csv)).

<!-- TABLES:END -->

## What to watch for

On the balanced subset the four general-purpose models are comparable, and each is higher than the row-mean brightness
reference.

The MAE that has only seen SEM images is lower than all four.

On all images every score drops sharply. The dominant class decides the number, not the model. Grouping results on
this dataset should be reported on a balanced subset.

I gave k-means the true number of classes. With a real unknown type you would not know it.

SAM2 is not in this table, because I did not run it in this experiment.

The intervals here reflect only the random start of k-means.

---

[Home](../README.md) · [← 6 · Q4 · Image noise](06_q4_image_noise.md) · [8 · Q6 · Another dataset →](08_q6_other_dataset.md)
