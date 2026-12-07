[Home](../README.md) · [← 7 · Q5 · Grouping without labels](07_q5_grouping_without_labels.md) · [9 · Benchmark design →](09_benchmark_design.md)

# 8 · Question 6: Do the models work on another dataset and task?

Yes. With no training on the new dataset, the best models tell normal from abnormal images well, and SAM2 and DINOv2
are comparable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/miic_examples_dark.png">
  <img alt="Two MIIC test images of integrated-circuit metal lines with their anomaly maps from frozen DINOv2 features. The normal image has a uniformly low map. The anomalous image has a small defect at the top left, marked by the expert outline, and its map is brightest at that place." src="readme/miic_examples_light.png" width="100%">
</picture>
<sub>Two MIIC test images with their anomaly maps from DINOv2, used with no training. In each group, normal and abnormal, the image shown is the one whose score is the group median. Both maps use one colour scale. <b>MIIC images: D. Cheng, DR-NTU (Data), doi:10.21979/N9/WBLTFI, and Huang et al., ICIP 2021. Licence CC BY-NC 4.0: non-commercial use only. The outline and the anomaly maps were added here. This figure is CC BY-NC 4.0. The other figures are CC BY 4.0 (<a href="../LICENSE-DATA">LICENSE-DATA</a>).</b></sub>

## How I tested it

A result on one dataset may be a property of that dataset. So I repeated the comparison on MIIC [10], [11]. It holds a
different kind of SEM image, integrated-circuit layouts, and poses a different task. Only normal images are available
for training, and the model has to find the abnormal ones.

The MIIC training folder, as distributed, also contains the test images. So the reference set (the normal images
each test image is compared with) comes only from the normal training images, and no test image is in it. The tables call this the clean protocol.

No model is trained here. Each model cuts an image into a grid of small squares and describes each square with a list
of numbers. A test image is scored by how far its squares lie from the most similar squares of the reference
set [18].

[AUROC](02_models_and_terms.md#terms) measures how well that score separates normal from abnormal images. 1 is perfect and 0.5 is
guessing.

SAM2 looks at the image in a 64×64 grid, and the other models use a coarser one. To check that SAM2's finer grid
alone does not explain its result, I ran every model again with the same 64×64 grid.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/miic_density_dark.png">
  <img alt="MIIC image AUROC of each model on its own grid of squares and on a 64 by 64 grid. The denser grid helps no ViT-B model: DINOv2 and MAE (Carinthia) are comparable, DINOv3, ViT (ImageNet) and CLIP drop. SAM2 at 0.966 stays comparable to DINOv2." src="readme/miic_density_light.png" width="100%">
</picture>
<sub>Hollow marker: each model's own grid. Filled marker: the same 64×64 grid for every model. Bars: 95% confidence interval over the 3 repeats. "higher" and "lower" are written only where the intervals do not overlap.</sub>

## Numbers

<!-- TABLES:BEGIN -->
_Full tables, per-class columns and supplementary tables: [results/tables.md](../results/tables.md)._

How to read these tables (± values, ★, ↓): [models and terms](02_models_and_terms.md#how-to-read-the-tables).

### Table 4. Spotting abnormal images on MIIC

1,272 normal and 116 abnormal test images. The reference set holds 2,000 normal training images and no test image (the "clean" protocol, [data/DATASET.md](../data/DATASET.md#miic)). Each test square is compared with its nearest reference square.

| model (no training) | image AUROC | pixel AUROC |
|---|---|---|
| SAM2 | ★ 0.966 ± 0.004 | ★ 1.000 ± 0.000 |
| DINOv2 | ★ 0.958 ± 0.008 | 0.999 ± 0.000 |
| MAE (Carinthia) | 0.940 ± 0.012 | 0.995 ± 0.000 |
| ViT (ImageNet) | 0.932 ± 0.020 | 0.996 ± 0.001 |
| DINOv3 | 0.926 ± 0.007 | 0.997 ± 0.001 |
| CLIP | 0.857 ± 0.007 | 0.996 ± 0.000 |

Pixel AUROC asks the same question for single pixels: how well the map separates abnormal pixels from normal ones, from 0.5 (guessing) to 1 (perfect). It is near its ceiling for every model.

With the training folder as distributed, which contains the test images, the same method gives: SAM2 0.886 ± 0.066, DINOv2 0.875 ± 0.088, MAE (Carinthia) 0.862 ± 0.080, ViT (ImageNet) 0.848 ± 0.050, DINOv3 0.844 ± 0.062, CLIP 0.778 ± 0.074. Every model has a lower average, and the repeats vary more. The intervals do not overlap for SAM2, ViT (ImageNet) and DINOv3; for DINOv2, MAE (Carinthia) and CLIP they overlap.

For context, Barusco et al. [1] (Table 3, same division into normal training and test images) report image AUROC 0.990 for CFA, 0.933 for PatchCore and 0.849 for PaDiM, printed there as percent. These are methods built for anomaly detection and trained on the normal images, and half of their test set also serves as validation. The best of them is higher than every value above.

#### Table 4b. The same 64×64 grid for every model

| model (no training) | its own grid | image AUROC, own grid | image AUROC, 64×64 grid |
|---|---|---|---|
| SAM2 | 64×64 | ★ 0.966 ± 0.004 | ★ 0.966 ± 0.004 |
| DINOv2 | 37×37 | ★ 0.958 ± 0.008 | ★ 0.959 ± 0.007 |
| MAE (Carinthia) | 32×32 | 0.940 ± 0.012 | 0.937 ± 0.001 |
| DINOv3 | 32×32 | 0.926 ± 0.007 | 0.913 ± 0.003 |
| ViT (ImageNet) | 32×32 | 0.932 ± 0.020 | 0.868 ± 0.003 |
| CLIP | 32×32 | 0.857 ± 0.007 | 0.806 ± 0.017 |

SAM2 enlarges each 512 × 512-pixel image to 1024 × 1024 pixels and describes it as a 64×64 grid of squares, one square per 16 × 16 pixels. In Table 4 the ViT-B models see a 32×32 grid (DINOv2 37×37). Here their input is enlarged to 1024 × 1024 pixels (DINOv2: 896 × 896), so every model has a 64×64 grid. The reference set and the scoring are unchanged.

<!-- TABLES:END -->

## What to watch for

With no training on MIIC, the best models reach an image AUROC above 0.95.

SAM2 and DINOv2 are comparable at both grid sizes. The denser grid helps no ViT-B model, so SAM2's result is not
explained by its finer grid.

SAM2 has the highest average at outlining defects. On this task it is not ahead of DINOv2.

The best method built for anomaly detection, CFA, reports a higher score on MIIC than any model here. The note
under Table 4 gives their numbers and how their test differs.

With the training folder used as distributed, every model has a lower average, and the repeats vary more. The
intervals do not overlap for SAM2, ViT (ImageNet) and DINOv3; for DINOv2, MAE (Carinthia) and CLIP they overlap. Those
numbers are under Table 4 too.

MIIC may be used for non-commercial research only. The conditions are on the
[data and licences page](11_data_and_licences.md#conditions-of-use).

---

[Home](../README.md) · [← 7 · Q5 · Grouping without labels](07_q5_grouping_without_labels.md) · [9 · Benchmark design →](09_benchmark_design.md)
