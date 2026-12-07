[Home](../README.md) · [← 8 · Q6 · Another dataset](08_q6_other_dataset.md) · [10 · Install and reproduce →](10_install_and_reproduce.md)

# 9 · How the benchmark is designed

Every model gets the same public data, the same fixed splits, the same preprocessing and the same scoring. Every
experiment is repeated three times.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/pipeline_dark.svg">
  <img alt="Pipeline: four public datasets (Carinthia-S, Carinthia, MIIC, NIST) feed six models combined with five ways of fitting them, evaluated on four tasks; every run writes one CSV row, and all tables and figures use only these rows." src="readme/pipeline_light.svg" width="100%">
</picture>

## Why a common benchmark

Deep-learning studies of SEM defect inspection are mostly evaluated on datasets that are not publicly released. That
prevents reproduction and a fair comparison between methods [1].

Meanwhile, general-purpose vision foundation models keep improving: SAM2 [2], DINOv2 [3], DINOv3 [4], CLIP [5] and
masked autoencoders (MAE) [6]. Their benchmarks cover everyday or generic industrial images, not SEM. One example is
the few-shot segmentation benchmark of Bensaid et al. [7].

So published SEM results use different data, splits and protocols, and cannot be compared directly. The reference numbers below show how far apart the settings are.

<!-- LITERATURE:BEGIN -->
## Published reference numbers

These come from different data, splits and protocols, so they cannot be compared directly with this benchmark. Values are quoted as printed in each paper: some use a 0–1 scale (IoU 0.884), others percent (IoU 89.6).

| source | ref | setting | reported |
|---|---|---|---|
| SAMSEM | [19] | IC metal-line SEM, SAM2 fine-tuned on 7 ICs | error rate as low as 0.72 % on images of the same ICs and as low as 5.53 % on 7 unseen ICs |
| SegSEM | [20] | SAM2, encoder-only fine-tune, 60 production SEM images | IoU 0.884, F1 0.941 |
| LithoSeg | [21] | lithography SEM, "Extreme" test split | IoU 89.6 |
| IC-DefectNCD | [22] | IC SEM anomaly detection, BEOL stage, 1 / 4 / all training images (k-shot) | image AUROC 92.7 / 95.3 / 97.6 |
| AOI-SSL | [23] | optical inspection of wire bonds; in-domain MAE (FasterViT-0 + UPerNet) vs ImageNet-supervised ResNet18 + U-Net++ | mIoU 60.3 vs 52.4 |
| Krishnamoorthy et al. | [24] | Carinthia, grouping without labels into 6 groups | NMI 0.203 (self-supervised); texture baselines 0.21–0.29 |
| Barusco et al. | [1] | MIIC anomaly detection | image AUROC CFA 99.0, PatchCore 93.3, PaDiM 84.9 |

<!-- LITERATURE:END -->

## The six questions

An engineer who wants to use a foundation model for SEM defect inspection needs answers to six practical questions.
Each one is an experiment with its own page.

| | question | why it matters | experiment |
|---|---|---|---|
| Q1 | [How many labelled images does each model need?](03_q1_labelled_images.md) | expert masks are the most expensive part of a new inspection step | outlining defects from 1 / 4 / 10 / all images per class |
| Q2 | [Does pre-training on the SEM images themselves help?](04_q2_in_domain_pretraining.md) | in-domain pre-training is the usual advice when images look unlike natural photos | MAE (Carinthia) against ViT (ImageNet) |
| Q3 | [Do the models raise false alarms on defect-free images?](05_q3_false_alarms.md) | most inspected sites are clean, so false alarms decide whether a model is usable | false-alarm rate and failure analysis |
| Q4 | [How much image noise can the models take?](06_q4_image_noise.md) | faster SEM scans are noisier; throughput depends on the noise a model tolerates | Poisson noise × contrast on the test images |
| Q5 | [Can the models group defects without any label?](07_q5_grouping_without_labels.md) | new defect types appear before anyone has labelled them | grouping without labels |
| Q6 | [Do the models work on another dataset and task?](08_q6_other_dataset.md) | a result on one dataset may be a property of that dataset | anomaly detection on MIIC |

## What is in this repository

1. A public, fixed protocol. It uses only public data (Carinthia-S, MIIC), fixed splits committed to the repository,
   and the same preprocessing and metrics for every model. Every experiment has at least 3 repeats and reports 95%
   confidence intervals.
2. A comparison of 14 setups. A setup is one model with one way of fitting it. They come from six backbones, five
   ways of fitting and two baselines, at four amounts of labels, with per-class and macro metrics.
3. Answers to the six questions above. Each has a figure and a table. Both are computed from the result CSVs, one row per run.
   The home page gives the answers in one line each.
4. Dataset diagnostics that affect anyone who uses these data: image borders in Carinthia that differ between
   classes, one inconsistent mask, a MIIC training folder that as distributed contains all test images, look-alike
   images between the MIIC training and test sets, and the NIST set-4 mask file, which is not binary in v1.0.0 and was
   corrected in v1.2 ([data/DATASET.md](../data/DATASET.md)).
5. Released artefacts: code, splits, per-run CSVs and the MAE (Carinthia) weights. Adding a model of your own is
   described on the [install page](10_install_and_reproduce.md#adding-a-model).

## Data

Carinthia [8] holds 4,591 SEM images of wafer defects in six classes. Carinthia-S [9] adds one expert mask per image
and is the main dataset here. The classes are numbered 1 to 6 and have no names.

The classes are very uneven. Class 3 holds 87 % of the images. Class 6 is defect-free. Beyond that, classes 2 and 5
have only 8 and 4 images. So averages, called "macro", use classes 1, 3 and 4.

MIIC [10], [11] is an independent set of integrated-circuit SEM images for anomaly detection. The NIST
detection-limit sets [12] are simulated images. I use them only as a reference scale on the noise axis. Licences and
conditions of use are on the [data and licences page](11_data_and_licences.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/classes_dark.png">
  <img alt="One example SEM image for each of the six Carinthia-S classes with the expert outline: classes 1 and 2 are long line-shaped defects, classes 3, 4 and 5 are compact particles of different size and texture, class 6 shows no defect. Class 3 has 4,008 images (87%), class 2 has 8 and class 5 has 4." src="readme/classes_light.png" width="100%">
</picture>
<sub>One test image per class with the expert outline. The counts are those of the whole dataset (4,591 images). Images: Carinthia-S, Kofler &amp; Hasić, CC BY 4.0.</sub>

## Models

The models and the ways of fitting them are described in plain words on the
[models and terms page](02_models_and_terms.md#models-at-a-glance). Their sources are ViT [13], DINOv2 [3], DINOv3 [4], CLIP [5],
MAE [6], SAM2 [2], ResNet-50 [14] with a UPerNet decoder [15], Sauvola thresholding [16] and LoRA [17]. Anomaly
detection needs no training and follows PatchCore [18].

## Protocol

| task | data | setups | scores |
|---|---|---|---|
| outlining defects from few labels (split A) | Carinthia-S; 1, 4, 10 or all labelled training images per class; 3 repeats | Sauvola; ResNet-50 + UPerNet with full fine-tuning; ViT (ImageNet), DINOv2, DINOv3, CLIP, MAE (Carinthia) and SAM2, fitted by linear head, LoRA, encoder fine-tuning or full fine-tuning | IoU, Dice, BF1@2px, ASSD, per class and macro; false-alarm rate on defect-free images |
| grouping without labels (split B) | Carinthia-S; all images, and one class held out | each model with no training, k-means | NMI, ARI, error in the number of classes |
| noise robustness (split C) | Carinthia-S test images degraded by Poisson noise × contrast | the 12 trained setups with all labels | Dice against measured SNR9, minimum credible SNR9 |
| spotting abnormal images | MIIC | each model with no training, nearest-neighbour scoring in the style of PatchCore | image and pixel AUROC |

The words used in the tables are explained in [Terms](02_models_and_terms.md#terms).

## Scoring rules

I report the average over at least 3 repeats ± the half-width of the 95% confidence interval (Student t). Per-class
and macro values stand side by side.

I call a setup better than another only where the 95% intervals do not overlap. Otherwise I report the two as
comparable. [How to read the tables](02_models_and_terms.md#how-to-read-the-tables) says the same with an example.

Every number in the tables comes from the result CSVs. `python results/make_tables.py` rebuilds them. The numbers
behind each figure are in the
Numbers section of its page, in [results/leaderboard.md](../results/leaderboard.md) and in
[results/tables.md](../results/tables.md).

## How the example images were chosen

The charts use only the numbers in `results/raw_csv/`. `python scripts/make_readme_figs.py` redraws all figures. The
image panels are predictions of the saved models, computed on the CPU.

The example images are chosen by fixed rules, not by eye. All of them come from the first repeat (split seed 0 in the code).

- Defect classes 1 to 5: the test image with the median IoU over four models trained on 10 images per class. Class 6:
  the first image by file name.
- The IoU or Dice printed in a tile is recomputed from the shown mask and checked against the per-image CSV.
- False-alarm examples follow the fixed rules of `scripts/make_qual_figs.py` and `scripts/make_qual_clip.py`.
- Noise figures use the same degradation code and noise seeds as the benchmark (`degrade/nist_grid.py`). The two
  setups shown are the all-labels setup with the highest clean test-set Dice and the one with the lowest test-set Dice
  at the strongest noise, ResNet-50 excluded.
- The noise curve uses Poisson λ = ∞, 915, 500, 250, 120, 60, 30, 15 and 7. A smaller λ means stronger noise, and ∞ is
  the original image.
- Curves over the number of labels use the model at the end of training for 1, 4 and 10 images, and the training step
  that scored best on the validation images for all labels.
- The grouping experiment crops 3 rows at the top and bottom edge of every image.
- The MIIC example uses the first repeat (reference-set seed 0). The image AUROC of that run is 0.957. The score of an image is the
  maximum of its anomaly map.
- In the 64×64 grid runs on MIIC, the reference set holds 8.2 million squares of 768 numbers each (12.6 GB). It stays
  in CPU memory and is searched on the GPU in groups. The distances are bit-identical to the single-pass search.

Limitations are on the [limitations page](12_limitations.md). Which model the results point to in which situation is on the
[home page](../README.md#which-model-for-which-situation).

---

[Home](../README.md) · [← 8 · Q6 · Another dataset](08_q6_other_dataset.md) · [10 · Install and reproduce →](10_install_and_reproduce.md)
